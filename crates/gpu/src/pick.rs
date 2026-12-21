//! Which physical device the engine opens, and what it has to offer.

use crate::{Error, Result, VkCtx};
use ash::vk;
use std::ffi::CStr;
use std::sync::OnceLock;

/// RADV family tags of the RDNA3 desktop chips (LLVM names gfx1100, gfx1101, gfx1102): RX 7900,
/// RX 7800 / 7700 and RX 7600 series and their Pro siblings. Only Navi31 as the RX 7900 XTX has
/// ever run this code.
const RDNA3_FAMILIES: [&str; 3] = ["(RADV NAVI31)", "(RADV NAVI32)", "(RADV NAVI33)"];

/// Extensions the engine cannot run without, and what each is for.
pub(crate) const REQUIRED: [(&CStr, &str); 2] = [
    (c"VK_EXT_memory_budget", "the VRAM check before every load"),
    (
        c"VK_KHR_cooperative_matrix",
        "the matrix products of the prompt pass",
    ),
];

static SELECTOR: OnceLock<String> = OnceLock::new();

/// Names the device every later [`crate::Gpu::new`] of this process opens: its index in
/// [`devices`] or a part of its name. Without it `AMD_ENGINE_DEVICE` is read, and without that the
/// RDNA3 card with the most VRAM is taken. The first call wins.
pub fn select_device(selector: &str) {
    let _ = SELECTOR.set(selector.to_string());
}

fn selector() -> Option<String> {
    SELECTOR
        .get()
        .cloned()
        .or_else(|| std::env::var("AMD_ENGINE_DEVICE").ok())
        .filter(|s| !s.is_empty())
}

static VRAM_CAP: OnceLock<u64> = OnceLock::new();

/// Caps the VRAM every later [`crate::Gpu::new`] of this process believes exists
/// (XT55 `--vram-cap-mib`): [`crate::Gpu::budget`] treats device-heap bytes above
/// the cap as nonexistent, so load-time sizing (weights spill, pool size)
/// reproduces a smaller card on a bigger one. First call wins; the env fallback
/// is `AMD_ENGINE_VRAM_CAP_MIB` (MiB). No cap (or a cap at/above the card) is a no-op.
pub fn set_vram_cap(mib: u64) {
    let _ = VRAM_CAP.set(mib << 20);
}

/// The VRAM cap in bytes, if set by [`set_vram_cap`] or the env fallback.
pub fn vram_cap() -> Option<u64> {
    VRAM_CAP.get().copied().or_else(|| {
        std::env::var("AMD_ENGINE_VRAM_CAP_MIB")
            .ok()?
            .parse::<u64>()
            .ok()
            .map(|g| g << 20)
    })
}

/// One physical device as the Vulkan loader lists it.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    /// Size of the largest device-local heap.
    pub vram: u64,
    /// One of the chips the engine was written for (RADV Navi31, Navi32 or Navi33).
    pub rdna3: bool,
}

impl std::fmt::Display for DeviceInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let note = if self.rdna3 {
            ""
        } else {
            "  (not RDNA3 on RADV)"
        };
        let gib = crate::gib(self.vram);
        write!(f, "{}: {}, {gib:.1} GiB{note}", self.index, self.name)
    }
}

unsafe fn list(instance: &ash::Instance) -> Result<Vec<(vk::PhysicalDevice, DeviceInfo)>> {
    unsafe {
        let all = instance
            .enumerate_physical_devices()
            .ctx("vkEnumeratePhysicalDevices")?;
        Ok(all
            .into_iter()
            .enumerate()
            .map(|(index, p)| {
                let pr = instance.get_physical_device_properties(p);
                let name = CStr::from_ptr(pr.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let mp = instance.get_physical_device_memory_properties(p);
                let vram = mp.memory_heaps[..mp.memory_heap_count as usize]
                    .iter()
                    .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|h| h.size)
                    .max()
                    .unwrap_or(0);
                let rdna3 =
                    pr.vendor_id == 0x1002 && RDNA3_FAMILIES.iter().any(|f| name.contains(f));
                let info = DeviceInfo {
                    index,
                    name,
                    vram,
                    rdna3,
                };
                (p, info)
            })
            .collect())
    }
}

/// The physical devices of this machine. Opens the Vulkan loader and asks it; no device is created.
pub fn devices() -> Result<Vec<DeviceInfo>> {
    with_instance(|instance| unsafe {
        list(instance).map(|l| l.into_iter().map(|(_, i)| i).collect())
    })
}

fn with_instance<T>(inspect: impl FnOnce(&ash::Instance) -> Result<T>) -> Result<T> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| Error::Loader(e.to_string()))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .ctx("vkCreateInstance")?;
        let found = inspect(&instance);
        instance.destroy_instance(None);
        found
    }
}

/// The index of the device `selector` names among `all`: a number is the index, anything else a
/// part of the name (case ignored).
fn find(all: &[DeviceInfo], selector: &str) -> Option<usize> {
    match selector.parse::<usize>() {
        Ok(i) if i < all.len() => Some(i),
        Ok(_) if selector.len() < 4 => None,
        _ => {
            let want = selector.to_lowercase();
            // "7900 XT" is also a substring of "7900 XTX". Prefer a complete
            // model name when both cards exist, retaining partial matching.
            let mut partial = None;
            for (i, d) in all.iter().enumerate() {
                let name = d.name.to_lowercase();
                if let Some((_, rest)) = name.split_once(&want) {
                    if !rest.starts_with(char::is_alphanumeric) {
                        return Some(i);
                    }
                    partial.get_or_insert(i);
                }
            }
            // A complete XT suffix must never fall back to a lone XTX.
            if want.split_whitespace().next_back() == Some("xt") {
                return None;
            }
            partial
        }
    }
}

fn found(all: &[DeviceInfo]) -> String {
    if all.is_empty() {
        return "the Vulkan loader lists no device".into();
    }
    let names: Vec<String> = all.iter().map(DeviceInfo::to_string).collect();
    format!("found {}", names.join("; "))
}

/// Validate the same selector as Gpu::new without creating a logical device or allocating VRAM.
pub fn validate_device() -> Result<()> {
    with_instance(|instance| unsafe { choose(instance).map(|_| ()) })
}

fn resolve(infos: &[DeviceInfo], selector: Option<&str>) -> Result<usize> {
    match selector {
        Some(s) => find(infos, s).ok_or_else(|| {
            Error::NoDevice(format!("no device matches {s:?}: {}", found(infos)))
        }),
        None => infos
            .iter()
            .filter(|d| d.rdna3)
            .max_by_key(|d| d.vram)
            .map(|d| d.index)
            .ok_or_else(|| {
                Error::NoDevice(format!(
                    "no RDNA3 Radeon card on the RADV driver (RX 7900 / 7800 / 7700 / 7600 series): {}; \
                     --device or AMD_ENGINE_DEVICE opens another one, unverified",
                    found(infos)
                ))
            }),
    }
}

/// The device to open. Without a selector ([`select_device`], `AMD_ENGINE_DEVICE`): the RDNA3 chip
/// with the largest device-local heap. With one: that device, whatever it is; anything but an RDNA3
/// chip on RADV is announced as unverified.
///
/// # Safety
/// `instance` must be a live instance.
pub(crate) unsafe fn choose(instance: &ash::Instance) -> Result<vk::PhysicalDevice> {
    let all = unsafe { list(instance)? };
    let infos: Vec<DeviceInfo> = all.iter().map(|(_, i)| i.clone()).collect();
    let pick = resolve(&infos, selector().as_deref())?;
    if !infos[pick].rdna3 {
        eprintln!(
            "crimson: opening {}: not an RDNA3 card on RADV, unverified",
            infos[pick].name
        );
    }
    let device = all[pick].0;
    let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut groups = vk::PhysicalDeviceSubgroupProperties::default();
    let mut features = vk::PhysicalDeviceVulkan13Features::default();
    unsafe {
        instance.get_physical_device_properties2(
            device,
            &mut vk::PhysicalDeviceProperties2::default()
                .push_next(&mut sizes)
                .push_next(&mut groups),
        );
        instance.get_physical_device_features2(
            device,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut features),
        );
    }
    if std::env::var_os("AMD_ENGINE_GPU_REPORT").is_some() {
        eprintln!(
            "subgroup default={} range={}..{} ops={:?} required={:?} full={}",
            groups.subgroup_size,
            sizes.min_subgroup_size,
            sizes.max_subgroup_size,
            groups.supported_operations,
            sizes.required_subgroup_size_stages,
            features.compute_full_subgroups
        );
    }
    require_subgroups(&infos[pick].name, &sizes, &groups, &features)?;
    Ok(device)
}

fn require_subgroups(
    name: &str,
    sizes: &vk::PhysicalDeviceSubgroupSizeControlProperties,
    groups: &vk::PhysicalDeviceSubgroupProperties,
    features: &vk::PhysicalDeviceVulkan13Features,
) -> Result<()> {
    let compute = vk::ShaderStageFlags::COMPUTE;
    if sizes.min_subgroup_size > 32
        || sizes.max_subgroup_size < 64
        || !sizes.required_subgroup_size_stages.contains(compute)
        || !groups.supported_stages.contains(compute)
        || features.subgroup_size_control == 0
        || features.compute_full_subgroups == 0
    {
        return Err(Error::Missing(format!(
            "{} needs compute support for full 32- and 64-lane subgroups (reported {} to {})",
            name, sizes.min_subgroup_size, sizes.max_subgroup_size
        )));
    }
    Ok(())
}

#[test]
fn rejects_missing_compute_wave_support() {
    let compute = vk::ShaderStageFlags::COMPUTE;
    let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties {
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        required_subgroup_size_stages: compute,
        ..Default::default()
    };
    let groups = vk::PhysicalDeviceSubgroupProperties {
        supported_stages: compute,
        ..Default::default()
    };
    let features = vk::PhysicalDeviceVulkan13Features::default()
        .subgroup_size_control(true)
        .compute_full_subgroups(true);
    let check = |s, g, f| require_subgroups("7800 XT (RADV NAVI32)", &s, &g, &f);
    check(sizes, groups, features).unwrap();
    assert!(check(sizes, groups, features.compute_full_subgroups(false)).is_err());
    assert!(check(sizes, groups, features.subgroup_size_control(false)).is_err());
    assert!(check(sizes, Default::default(), features).is_err());
    sizes.max_subgroup_size = 32;
    assert!(check(sizes, groups, features).is_err());
    sizes.max_subgroup_size = 64;
    sizes.min_subgroup_size = 64;
    assert!(check(sizes, groups, features).is_err());
    sizes.min_subgroup_size = 32;
    sizes.required_subgroup_size_stages = vk::ShaderStageFlags::empty();
    assert!(check(sizes, groups, features).is_err());
}

/// The error for a required extension the device does not have.
pub(crate) fn missing(extension: &CStr, purpose: &str, device: &str) -> Error {
    Error::Missing(format!(
        "{device} has no {} (needed for {purpose}): a newer Mesa (RADV) provides it",
        extension.to_string_lossy()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_by_index_and_name() {
        let d = |index, name: &str, rdna3| DeviceInfo {
            index,
            name: name.into(),
            vram: 1 << 30,
            rdna3,
        };
        let all = [
            d(0, "AMD Radeon RX 7900 XTX (RADV NAVI31)", true),
            d(1, "llvmpipe (LLVM 20.1, 256 bits)", false),
            d(2, "AMD Radeon RX 7900 XT (RADV NAVI31)", true),
            d(3, "AMD Radeon RX 7800 XT (RADV NAVI32)", true),
        ];
        assert_eq!(find(&all, "1"), Some(1));
        assert_eq!(find(&all, "4"), None);
        assert_eq!(find(&all, "7900 xt"), Some(2));
        assert_eq!(find(&all[..1], "7900 XT"), None);
        assert_eq!(find(&all[..1], "XT"), None);
        assert_eq!(find(&[all[2].clone(), all[0].clone()], "7900 XT"), Some(0));
        assert_eq!(find(&[all[2].clone(), all[0].clone()], "7900 XTX"), Some(1));
        assert_eq!(find(&all, "7900"), Some(0));
        assert_eq!(find(&[d(0, "Radeon AI PRO R9700", false)], "9700"), Some(0));
        assert_eq!(find(&all, "7900 xtx"), Some(0));
        assert_eq!(find(&all, "7800 xt"), Some(3));
        assert_eq!(find(&all, "navi3"), Some(0));
        assert_eq!(find(&all, "navi31"), Some(0));
        assert_eq!(find(&all, "LLVMpipe"), Some(1));
        assert_eq!(find(&all, "arc"), None);
        assert_eq!(resolve(&all, Some("7900 xt")).unwrap(), 2);
        assert!(resolve(&all, Some("4")).is_err());
        assert!(resolve(&all, Some("missing")).is_err());
        assert!(resolve(&[], None).is_err());
        assert!(resolve(&all[1..2], None).is_err());
        assert!(found(&all).contains("1: llvmpipe"));
        assert!(found(&all).contains("not RDNA3"));
    }
}

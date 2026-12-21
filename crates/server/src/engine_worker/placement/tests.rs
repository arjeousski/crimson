use super::*;
#[test]
fn only_a_complete_load_commits_the_automatic_count() {
    let mut placement = Placement::default();
    placement.configure(true, None, None, None).unwrap();
    let setup = |count| Setup {
        hot: 0,
        chunk: Some(1024),
        batch: Some(1024),
        cache: Some(0),
        park: 0,
        plan: Some((count, json!({"layers": [0,1]}))),
    };
    drop(setup(20));
    assert_eq!(placement.committed.get(), None);
    let report = placement.report.as_ref().unwrap();
    assert!(report.lock().unwrap().is_null());
    setup(2).commit(&placement);
    assert_eq!(placement.committed.get(), Some(&2));
    assert_eq!(report.lock().unwrap()["layers"], json!([0, 1]));
}

#[test]
fn explicit_zero_conflicts_and_mib_cannot_wrap() {
    let config = |auto, n: Option<&str>, cap: Option<&str>| {
        Placement::default().configure(auto, n.map(str::to_owned), cap.map(str::to_owned), None)
    };
    assert_eq!(config(false, None, None), Ok(0));
    for n in 0..=40 {
        assert_eq!(config(false, Some(&n.to_string()), None), Ok(n));
        assert!(config(true, Some(&n.to_string()), None).is_err());
    }
    for n in ["41", "-1", "no", "0.1"] {
        assert!(config(false, Some(n), None).is_err());
    }
    for cap in ["0", "-1", "", "17592186044416", "18446744073709551615"] {
        assert!(config(true, None, Some(cap)).is_err());
    }
    assert!(config(true, None, Some("17592186044415")).is_ok());
}

#[test]
fn admission_is_the_default_serving_path() {
    // The flip: with no placement flags at all, admission (auto) is now the default serving
    // path; --host-expert-layers N opts back out to the legacy fit-or-fail gate with a count.
    let mut opt = Options::serving();
    configure(&mut opt, |_| None, |_| false).unwrap();
    assert!(opt.placement.auto && opt.placement.enabled());

    let mut manual = Options::serving();
    configure(
        &mut manual,
        |k| (k == "--host-expert-layers").then_some("4".to_string()),
        |_| false,
    )
    .unwrap();
    assert!(!manual.placement.auto);
    assert_eq!(manual.host_expert_layers, 4);
}

#[test]
fn the_chunk_retry_only_works_if_the_reserve_follows() {
    use engine::budget::Budgets;
    // The 2048->1024 retry is dead unless the reserve floor tracks the chunk: with the
    // PF_MAX prefill term pinned, `local.max(reserve)` cannot drop and no smaller chunk
    // ever spills less. The floor must fall by exactly the prefill-scratch delta.
    let ctx = 262_144;
    let mt = engine::budget::moe_target_mib();
    let pf_big = Decoder::prefill_plan(ctx, 2048).bytes();
    let pf_small = Decoder::prefill_plan(ctx, 1024).bytes();
    assert!(pf_small < pf_big);
    let floor = |pf: u64| Budgets::compute(ctx, 65_536, true, pf, 1, mt).total();
    assert_eq!(floor(pf_big) - floor(pf_small), pf_big - pf_small);
}

//! Gate: the engine's training runs against an independent reference.
//!
//! `exercises/L2/train_mlp.py` trains the same networks on the same data with gradients from JAX
//! and banks the loss after every epoch in `tests/fixtures/ref_<name>.txt`. This test repeats the
//! runs in the engine and demands agreement to ten significant digits.
//!
//! If a case file changes (new data set definition, new starting weights), the test fails on the
//! "case file is stale" assertion: re-export the cases and rerun the Python reference.

use mlqc_engine::fixture::{case_to_text, cases, parse_reference};
use mlqc_engine::Trainer;
use std::path::Path;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-3)
}

#[test]
fn training_matches_the_python_reference() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for case in cases() {
        let case_path = dir.join(format!("case_{}.txt", case.name));
        let banked = std::fs::read_to_string(&case_path)
            .unwrap_or_else(|_| panic!("{} missing: run `cargo run -p mlqc-engine --example export_cases`", case_path.display()));
        assert!(mlqc_engine::fixture::same_case(&banked, &case_to_text(&case)), "case file for {} is stale: re-export and rerun the Python reference", case.name);

        let ref_path = dir.join(format!("ref_{}.txt", case.name));
        let reference = parse_reference(
            &std::fs::read_to_string(&ref_path)
                .unwrap_or_else(|_| panic!("{} missing: run exercises/L2/train_mlp.py on the case", ref_path.display())),
        );
        assert_eq!(reference.losses.len(), case.epochs + 1, "{}: reference has the wrong number of epochs", case.name);

        let mut t = Trainer::new(case.cfg.clone());
        for _ in 0..case.epochs {
            t.step_epoch();
        }
        for (e, (got, want)) in t.history.iter().zip(&reference.losses).enumerate() {
            assert!(close(got.0, want.0, 1e-10), "{} epoch {e}: training loss {} vs reference {}", case.name, got.0, want.0);
            assert!(close(got.1, want.1, 1e-10), "{} epoch {e}: validation loss {} vs reference {}", case.name, got.1, want.1);
        }
        let params = t.net.flat_params();
        assert_eq!(params.len(), reference.params.len());
        for (i, (got, want)) in params.iter().zip(&reference.params).enumerate() {
            assert!(close(*got, *want, 1e-9), "{} parameter {i}: {got} vs reference {want}", case.name);
        }
    }
}

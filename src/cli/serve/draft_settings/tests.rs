use clap::{CommandFactory, FromArgMatches};
use legion::spec::SpecConfig;

use crate::cli::{Cli, Command};

fn parse(args: &[&str]) -> Result<SpecConfig, clap::Error> {
    crate::cli::on_big_stack(|| {
        // Isolate these tests from the caller's environment without changing process state.
        let command = Cli::command().mut_subcommand("serve", |c| {
            c.mut_arg("spec_draft_temperature", |a| a.env(None::<&str>))
                .mut_arg("spec_min_confidence", |a| a.env(None::<&str>))
        });
        let matches = command
            .try_get_matches_from(["legion", "serve"].into_iter().chain(args.iter().copied()))?;
        match Cli::from_arg_matches(&matches)?.command {
            Command::Serve(args) => Ok(args.engine.spec().unwrap()),
            _ => unreachable!(),
        }
    })
}

#[test]
fn draft_flags_reach_spec_config() {
    for kind in ["dflash", "dspark"] {
        let base = ["--spec", kind, "--spec-draft", "draft.gguf"];
        let defaults = parse(&base).unwrap();
        assert_eq!(defaults.draft_temperature, 0.0);
        assert_eq!(defaults.min_confidence, None);
        for (temperature, confidence) in [("0", "0"), ("0.75", "0.3"), ("2", "1")] {
            let args = [
                base.as_slice(),
                &[
                    "--spec-draft-temperature",
                    temperature,
                    "--spec-min-confidence",
                    confidence,
                ],
            ]
            .concat();
            let config = parse(&args).unwrap();
            assert_eq!(
                config.draft_temperature,
                temperature.parse::<f32>().unwrap()
            );
            assert_eq!(config.min_confidence, Some(confidence.parse().unwrap()));
        }
    }
}

#[test]
fn invalid_draft_flags_are_clap_errors() {
    for (flag, values) in [
        ("--spec-draft-temperature", &["-0.1", "NaN", "abc"][..]),
        (
            "--spec-min-confidence",
            &["-0.1", "1.1", "NaN", "inf", "abc"],
        ),
    ] {
        for value in values {
            let arg = format!("{flag}={value}");
            let error = parse(&[&arg]).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
            assert!(error.to_string().contains(flag));
        }
    }
}

#[test]
fn serve_help_documents_draft_flags() {
    let help = crate::cli::on_big_stack(|| {
        Cli::command()
            .try_get_matches_from(["legion", "serve", "--help"])
            .unwrap_err()
    });
    assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
    let help = help.to_string();
    for text in [
        "--spec-draft-temperature",
        "--spec-min-confidence",
        "LEGION_SPEC_DRAFT_TEMPERATURE",
        "LEGION_SPEC_DRAFT_MIN_CONFIDENCE",
        "greedy point-mass drafts",
        "unset: no cut",
    ] {
        assert!(help.contains(text), "missing {text} in {help}");
    }
}

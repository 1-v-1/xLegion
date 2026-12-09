use super::*;

fn never() -> usize {
    panic!("an explicit --device must not ask the driver")
}

#[test]
fn explicit_device_is_taken_as_given() {
    for built in [false, true] {
        assert_eq!(pick(Some(DeviceArg::Cpu), built, never), DeviceArg::Cpu);
        assert_eq!(pick(Some(DeviceArg::Cuda), built, never), DeviceArg::Cuda);
    }
}

#[test]
fn default_is_cuda_when_a_device_is_present() {
    assert_eq!(pick(None, true, || 1), DeviceArg::Cuda);
    assert_eq!(pick(None, true, || 4), DeviceArg::Cuda);
}

#[test]
fn default_is_cpu_without_a_device() {
    assert_eq!(pick(None, true, || 0), DeviceArg::Cpu);
}

#[test]
fn default_is_cpu_without_the_cuda_feature() {
    assert_eq!(pick(None, false, never), DeviceArg::Cpu);
}

#[test]
fn this_build_without_cuda_defaults_to_cpu() {
    if !cfg!(feature = "cuda") {
        assert_eq!(
            pick(None, cfg!(feature = "cuda"), cuda_device_count),
            DeviceArg::Cpu
        );
        assert_eq!(cuda_device_count(), 0);
    }
}

#[test]
fn device_flag_is_optional() {
    use clap::Parser as _;

    use crate::cli::{Cli, Command};
    let flag = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        match Cli::try_parse_from(argv).unwrap().command {
            Command::Serve(args) => args.engine.model.device_flag,
            _ => unreachable!("the parser returned a command other than serve"),
        }
    };
    assert_eq!(flag(&[]), None);
    assert_eq!(flag(&["--device", "cpu"]), Some(DeviceArg::Cpu));
    assert_eq!(flag(&["--device", "cuda"]), Some(DeviceArg::Cuda));
}

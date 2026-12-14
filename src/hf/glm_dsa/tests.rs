//! GLM-5.4's loop keys from a config: the spellings it may ship with, and partial loops.

use serde_json::json;

use super::*;

#[test]
fn no_loop_keys_is_no_loop() {
    let c = json!({"model_type": "glm_moe_dsa", "num_hidden_layers": 78});
    assert_eq!(config_loop(&c).unwrap(), None);
}

#[test]
fn every_spelling_gives_the_same_loop() {
    let want = Some((27, 54, 2));
    for c in [
        json!({"loop_start_layer": 27, "loop_end_layer": 54, "num_loops": 2}),
        json!({"loop_start": 27, "loop_end": 54, "loop_count": 2}),
        json!({"loop_layers": [27, 54], "loop_iterations": 2}),
        json!({"looped_layers": [27, 54], "num_loop_iterations": 2}),
        json!({"text_config": {"loop_range": [27, 54], "loop_times": 2}}),
        json!({"loop_config": {"start_layer": 27, "end_layer": 54, "num_iterations": 2}}),
        json!({"text_config": {"loop_config": {"loop_start": 27, "loop_end": 54,
            "num_loops": 2}}}),
    ] {
        assert_eq!(config_loop(&c).unwrap(), want, "{c}");
    }
}

#[test]
fn partial_or_bad_loops_are_refused() {
    for c in [
        json!({"loop_start_layer": 27, "num_loops": 2}),
        json!({"loop_layers": [27, 54]}),
        json!({"num_loops": 2}),
        json!({"loop_layers": [27], "num_loops": 2}),
        json!({"loop_layers": [54, 27], "num_loops": 2}),
        json!({"loop_layers": [27, 54], "num_loops": 0}),
        json!({"loop_layers": [27, 54], "num_loops": 1.5}),
        json!({"loop_start": 27, "loop_end": 54, "loop_layers": [27, 54], "num_loops": 2}),
    ] {
        assert!(config_loop(&c).is_err(), "{c}");
    }
}

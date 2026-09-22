import test_fused_multilevel_integration as test
from multi_level_two_stage_delta_attention_phase2_dev import MultiLevelTwoStageDeltaAttention

test.MultiLevelTwoStageDeltaAttention = MultiLevelTwoStageDeltaAttention

if __name__ == "__main__":
    test.main()

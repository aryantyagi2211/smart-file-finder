from eval import compare_vision_tiers


def test_comparison_includes_qwen_gemma_and_low_tier_smol():
    registry = compare_vision_tiers._read_registry()

    comparisons = compare_vision_tiers._build_comparisons(registry)

    assert [(model["repo_id"], tier) for model, tier in comparisons] == [
        ("HuggingFaceTB/SmolVLM-500M-Instruct", "small"),
        ("unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit", "mid"),
        ("google/gemma-4-E2B-it", "mid"),
    ]


def test_qwen_decision_allows_at_most_one_fewer_top1_case():
    assert compare_vision_tiers.choose_default_vision_model(4, 5) == "qwen"
    assert compare_vision_tiers.choose_default_vision_model(3, 5) == "gemma"


def test_gpu_memory_metric_uses_device_memory_instead_of_allocator_bytes():
    class FakeCuda:
        @staticmethod
        def mem_get_info():
            return 1024, 4096

    class FakeTorch:
        cuda = FakeCuda()

    assert compare_vision_tiers._gpu_memory_used_bytes(FakeTorch) == 3072

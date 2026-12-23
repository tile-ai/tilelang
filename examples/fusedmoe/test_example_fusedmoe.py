import torch
import tilelang.language as T
import tilelang.testing
import example_fusedmoe_tilelang
from example_fusedmoe_torch import clone_data, generate_input, ref_kernel


def test_example_fusedmoe_tilelang():
    example_fusedmoe_tilelang.main(
        d_hidden=1024, d_expert=256, n_routed_experts=8, n_shared_experts=1, n_experts_per_token=4, batch_size=1, seq_len=1024
    )


def test_example_fusedmoe_tilelang_repeated_forward():
    """Verify reusing a single MoE module across calls does not accumulate previous routed outputs."""
    data_a = generate_input(
        dhidden=256,
        dexpert=128,
        nroutedexperts=4,
        nsharedexperts=1,
        nexpertspertoken=2,
        bs=1,
        seqlen=256,
        seed=81394,
    )
    input_a, weights, config = data_a
    gen = torch.Generator(device="cuda")
    gen.manual_seed(99991)
    input_b = torch.randn_like(input_a, generator=gen)

    dtype_str = T.float16
    shared_kernel = example_fusedmoe_tilelang.moe_forward_tilelang_shared.compile(
        dhidden=config["d_hidden"],
        dexpert=config["d_expert"] * config["n_shared_experts"],
        num_tokens=config["batch_size"] * config["seq_len"],
        dtype=dtype_str,
    )
    routed_kernel = example_fusedmoe_tilelang.moe_forward_tilelang_routed.compile(
        dhidden=config["d_hidden"],
        dexpert=config["d_expert"],
        n_routed_experts=config["n_routed_experts"],
        dtype=dtype_str,
        group_sum=config["batch_size"] * config["seq_len"] * config["n_experts_per_token"],
        group_count=config["n_routed_experts"],
        block_token=128,
        block_dhidden=128,
        block_dexpert=128,
        threads=256,
        num_stages=1,
    )
    moe = example_fusedmoe_tilelang.MoE(config, shared_kernel, routed_kernel, clone_data(weights), padding_M=128)

    out_a1 = moe(input_a).float()
    out_b = moe(input_b).float()
    out_a2 = moe(input_a).float()

    ref_a = ref_kernel(clone_data((input_a, weights, config))).float()
    ref_b = ref_kernel(clone_data((input_b, weights, config))).float()

    torch.testing.assert_close(out_a1, ref_a, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_b, ref_b, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_a2, ref_a, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_a2, out_a1, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    tilelang.testing.main()

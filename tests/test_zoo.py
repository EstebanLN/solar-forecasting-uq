"""solar_uq.zoo is the one place where models are built from the parameters of a search."""
import torch

from solar_uq import zoo
from solar_uq.lora import Head, apply_lora, frozen_features
from solar_uq.models.graphsage_lstm import SHELLS, GraphSAGELayer, grid_adjacency
from solar_uq.sgld import sampling_mode
from solar_uq.variance_net import make_variance_model

BANDS = {"mean": [0.0] * 16, "std": [1.0] * 16}
BP = {
    "surface_only": dict(emb_dim=16, hidden_t=16, n_lstm_layers=2, dropout=0.1),
    "mlp": dict(n_layers=2, hidden_dim=32, dropout=0.1),
    "surface_mlp": dict(n_layers=2, hidden_dim=32, dropout=0.1),
    "resnet": dict(base=8, emb_dim=16, hidden_t=16, dropout=0.1, n_lstm_layers=2),
    "graphsage": dict(hidden_g=16, n_sage_layers=2, hidden_t=16, n_lstm_layers=2,
                      dropout_head=0.1, concat_agg=True, k_neighbors=4),
    "convgraph": dict(base_c=8, emb_c=16, base_n=8, emb_n=16, hidden_g=16, n_sage_layers=1,
                      concat_agg=True, hidden_t=16, n_lstm_layers=2, dropout=0.1),
}
BP["graphsage_fixed"] = {k: v for k, v in BP["graphsage"].items() if k != "k_neighbors"}
BP["fusion_resnet"] = dict(BP["resnet"], tab_hidden=16)
BP["fusion_graphsage"] = dict(BP["graphsage"], tab_hidden=16)
B, L = 3, 3


def feed(arch):
    sat, graph, tab = torch.randn(B, L, 16, 16, 16), torch.randn(B, L, 256, 16), torch.randn(B, L, 9)
    return {"surface_only": (tab,), "surface_mlp": (tab,), "mlp": (sat,), "resnet": (sat,),
            "graphsage": (graph,), "graphsage_fixed": (graph,),
            "convgraph": (sat, torch.randn(B, L, 8, 16, 16, 16), torch.randn(B, L, 8, 2)),
            "fusion_resnet": (sat, tab), "fusion_graphsage": (graph, tab)}[arch]


def build(arch):
    torch.manual_seed(0)
    return zoo.build_model(arch, BP[arch], patch=16, L=L, d_tab=9, bands=BANDS)


def test_every_architecture_builds_reproducibly_and_forecasts():
    for arch in zoo.ARCHS:
        a, b, x = build(arch).eval(), build(arch), feed(arch)
        sa, sb = a.state_dict(), b.state_dict()
        assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa), arch
        assert a(*x).shape == (B,) and a(*x).isfinite().all(), arch
        assert make_variance_model(b).eval()(*x).shape == (B, 2), arch


def test_adapters_go_on_the_head_of_every_architecture():
    for arch in zoo.ARCHS:
        layers = [r["layer"] for r in apply_lora(build(arch), rank=4, n_last=2)]
        assert all(name.split(".")[-2] in ("head", "net") for name in layers), (arch, layers)


def test_the_head_repeats_every_architecture():
    for arch in zoo.ARCHS:
        m, x = build(arch), feed(arch)
        apply_lora(m, rank=4)
        h, _ = frozen_features(m, Head(m), [(*x, torch.zeros(B))], "cpu")          # raises if it does not
        assert len(h) == B, arch


def test_sampling_mode_makes_the_network_a_function_of_its_weights_only():
    for arch in zoo.ARCHS:
        m, x = build(arch), feed(arch)
        with torch.no_grad():
            want = m.eval()(*x)
            sampling_mode(m)
            torch.testing.assert_close(m(*x), want, msg=arch)
            torch.testing.assert_close(m(*(v[:1] for v in x)), want[:1], msg=arch)     # no minibatch statistics
        m(*x).sum().backward()


def test_a_graph_layer_averages_the_neighbours_it_should():
    P, F = 5, 3
    x = torch.randn(P * P, F)
    for k, r2 in SHELLS.items():
        for weighted in (True, False):
            got = grid_adjacency(P, k, weighted) @ x
            assert int((grid_adjacency(9, k)[4 * 9 + 4] > 0).sum()) == k
            for i in range(P * P):
                num, den = torch.zeros(F), 0.0
                for j in range(P * P):
                    d2 = (i // P - j // P) ** 2 + (i % P - j % P) ** 2
                    if 0 < d2 <= r2:
                        w = d2 ** -0.5 if weighted else 1.0
                        num, den = num + w * x[j], den + w
                torch.testing.assert_close(got[i], num / den)


def test_frames_of_a_batch_do_not_mix_in_the_graph():
    layer, adj, x = GraphSAGELayer(4, 8), grid_adjacency(4), torch.randn(2, 3, 16, 4)
    torch.testing.assert_close(layer(x, adj)[1, 2], layer(x[1, 2], adj))


def test_convgraph_sees_where_its_tiles_are():
    m = build("convgraph").eval()
    centre, tiles, pos = feed("convgraph")
    order = torch.randperm(8)
    assert torch.allclose(m(centre, tiles, pos), m(centre, tiles[:, :, order], pos[:, :, order]), atol=1e-5)
    assert not torch.allclose(m(centre, tiles, pos), m(centre, tiles, -pos), atol=1e-5)


def test_the_two_mlps_differ_only_in_their_input():
    images, surface = build("mlp").inner.net, build("surface_mlp").net
    assert (images[0].in_features, surface[0].in_features) == (L * 16, L * 9)
    assert [str(m) for m in images[1:]] == [str(m) for m in surface[1:]]

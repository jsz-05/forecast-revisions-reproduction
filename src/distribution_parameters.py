"""Extract native scalar-mixture parameters without changing their distributions."""


def parameters(compact):
    cs = compact.base_dist.components
    out = {
        "loc": compact.loc.numpy(),
        "scale": compact.scale.numpy(),
        "weights": compact.base_dist.weights.probs.numpy(),
    }
    for prefix, c, names in [
        ("student", cs[0], ["df", "loc", "scale"]),
        ("normal", cs[1], ["loc", "scale"]),
        ("nb", cs[2], ["total_count", "logits"]),
        ("lognormal", cs[3], ["loc", "scale"]),
    ]:
        for name in names:
            out[prefix + "_" + ("count" if name == "total_count" else name)] = getattr(
                c, name
            ).numpy()
    return out

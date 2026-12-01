import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_mnist_gan_shapes_and_gradients():
    import torch
    from torch import nn
    ns = load_definitions("mnist_gan.ipynb", {"Generator", "Discriminator"}, {"torch": torch, "nn": nn})
    generator = ns["Generator"](100, 784)
    discriminator = ns["Discriminator"](784, 1)
    generated = generator(torch.randn(4, 100))
    assert generated.shape == (4, 784)
    assert generated.abs().max() <= 1
    logits = discriminator(generated)
    assert logits.shape == (4, 1)
    nn.BCEWithLogitsLoss()(logits, torch.ones_like(logits)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in generator.parameters())

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import altair as alt
    import pandas as pd
    import umap
    from datasets import load_dataset

    return alt, load_dataset, pd, umap


@app.cell
def _(load_dataset, pd):
    # Embeddings (CLIP) and the matching test images
    emb = pd.read_csv(
        "https://raw.githubusercontent.com/UNC-BIOS-512/jupyterlite/main/data/bloodmnist-emb.csv.gz"
    )
    images = load_dataset("danjacobellis/bloodmnist_224", split="test")
    cell_types = [
        "basophil",
        "eosinophil",
        "erythroblast",
        "immature granulocyte",
        "lymphocyte",
        "monocyte",
        "neutrophil",
        "platelet",
    ]
    assert len(emb) == len(images)
    assert emb["label"].tolist() == [x[0] for x in images["label"]]
    return cell_types, emb, images


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Steps

    1. Make a UMAP of embeddings
    2. Select points on image in UMAP and visualize the images
    """)
    return


@app.cell
def _(alt, cell_types, emb, mo, pd, umap):
    embedding = umap.UMAP(random_state=0).fit_transform(emb.drop(columns="label"))

    umap_df = pd.DataFrame(
        {
            "umap_1": embedding[:, 0],
            "umap_2": embedding[:, 1],
            "cell_type": emb["label"].map(dict(enumerate(cell_types))),
        }
    )

    brush = alt.selection_interval()
    umap_chart = mo.ui.altair_chart(
        alt.Chart(umap_df)
        .mark_circle(size=25, opacity=0.6)
        .encode(
            x=alt.X("umap_1", title="UMAP 1"),
            y=alt.Y("umap_2", title="UMAP 2"),
            color=alt.Color("cell_type:N", title="Cell type"),
            tooltip=["cell_type"],
        )
        .add_params(brush)
        .properties(width=500, height=400, title="UMAP of CLIP embeddings")
    )
    umap_chart
    return (umap_chart,)


@app.cell(hide_code=True)
def _(images, mo, umap_chart):
    import base64

    selected = umap_chart.value
    _image_bytes = images.data.column("image")
    _max_tiles = 64


    def _tile_uri(i):
        raw = _image_bytes[int(i)]["bytes"].as_py()
        return "data:image/webp;base64," + base64.b64encode(raw).decode()


    if len(selected) == 0:
        _grid = mo.md("Drag a rectangle over the UMAP to select cells.")
    else:
        _idx = list(selected.index)[:_max_tiles]
        _tiles = "".join(
            f'<figure style="margin:0">'
            f'<img src="{_tile_uri(i)}" style="width:100%;display:block;border-radius:4px"/>'
            f'<figcaption style="font-size:10px;text-align:center">{selected.loc[i, "cell_type"]}</figcaption>'
            f"</figure>"
            for i in _idx
        )
        _more = (
            f"<p>Showing {len(_idx)} of {len(selected)} selected cells.</p>"
            if len(selected) > _max_tiles
            else ""
        )
        _grid = mo.Html(
            f'<div style="display:grid;grid-template-columns:repeat(8,1fr);gap:8px;max-width:720px">'
            f"{_tiles}</div>{_more}"
        )
    _grid
    return


if __name__ == "__main__":
    app.run()

from typing import Optional, Tuple

import matplotlib.colors as clr
import matplotlib.pyplot as plt
import numpy as np


# NDVI colormap used for quick training previews.
CMAP_NDVI = clr.LinearSegmentedColormap.from_list(
    "ndvi",
    [
        "#cbbe9a",
        "#fffde4",
        "#bccea5",
        "#66985b",
        "#2e6a32",
        "#123f1e",
        "#0e371a",
        "#01140f",
        "#000d0a",
    ],
    N=256,
)
CMAP_NDVI.set_bad(color="white")


def rainprint(
    x: np.ndarray,
    save_path: str = "heatmap_output.png",
    figsize: Tuple[int, int] = (36, 6),
    nan_color: str = "white",
    label_fontsize: int = 10,
    label_offset: float = 220,
) -> Optional[str]:
    x = x.detach().cpu().numpy()
    try:
        if x.ndim != 5 or x.shape[1] != 15 or x.shape[2] != 1:
            raise ValueError("Input data must have shape [B, 15, 1, H, W].")

        num_batches, num_samples, _, _, _ = x.shape
        fig, axes = plt.subplots(
            num_batches,
            num_samples,
            figsize=figsize,
            squeeze=False,
        )

        CMAP_NDVI.set_bad(color=nan_color)
        im = None
        for b in range(num_batches):
            for s in range(num_samples):
                ax = axes[b, s]
                sample = x[b, s, 0]

                if len(sample.shape) == 3:
                    sample = sample.squeeze(2)

                im = ax.imshow(sample, cmap=CMAP_NDVI, norm=None, vmin=0, vmax=1)
                ax.axis("off")

                if s == 0:
                    ax.text(
                        0,
                        label_offset,
                        f"Batch {b + 1}",
                        color="black",
                        fontsize=label_fontsize,
                        ha="left",
                        va="top",
                        transform=ax.transData,
                    )

        cbar = fig.colorbar(
            im,
            ax=axes.ravel().tolist(),
            orientation="horizontal",
            fraction=0.05,
            pad=0.05,
        )
        cbar.set_label("NDVI", fontsize=12)

        plt.savefig(
            save_path,
            bbox_inches="tight",
            pad_inches=0,
            dpi=300,
            facecolor="white",
        )
        plt.close(fig)
        return save_path

    except Exception as e:
        print(f"Visualization failed: {str(e)}")
        return None

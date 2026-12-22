# From facade labels to room redesigns

**B.Tech thesis · Computer vision · Manipal University Jaipur**

A building facade gives a generator a grid of windows and doors to follow. A room photograph poses a different problem. How do you change the style while keeping the furniture and the room recognisable?

[Read the thesis](Vikram_Kumar_Bachelor_Thesis_BTech_IT_MUJ.pdf) · [Try the room example](ControlNet_%26_Zero-Shot_Learning.ipynb) · [Browse the training experiments](GANs_Facade_Generation.ipynb)

## Three experiments

| Question | Method | What to inspect |
| --- | --- | --- |
| Can a model learn a distribution of interiors? | A GAN trains on 64 × 64 crops from `hammer888/interior_style_dataset`. | In the [GAN notebook](GANs_Facade_Generation.ipynb), compare generated grids across epochs and look for repeated layouts. |
| Can a label map constrain a facade? | The second half of the same notebook trains a paired Pix2Pix model on 256 × 256 facade examples. | Compare each input, generated facade and paired target. Examine reconstruction loss alongside the discriminator loss. |
| Can a photograph guide a new room design? | CLIP ranks room labels. ControlNet guides diffusion with an edge map. [Additional studies](Interior_Design_Stable_Diffusion.ipynb) explore depth, semantic masks and inpainting. | Compare the input geometry, the conditioning image and the output. Check door frames, wall boundaries and furniture placement. |

## Start with one photograph

Open [ControlNet and zero-shot classification](ControlNet_%26_Zero-Shot_Learning.ipynb) in a fresh GPU notebook runtime with PyTorch. Download the raw notebook if the browser preview is unavailable.

1. Upload a room photograph you have permission to process. Point `input_path` at it. The example uses a centre crop and resizes it to 512 × 512.
2. Run the setup and CLIP cells. Review the suggested room type. The model must choose from seven labels, so correct the label in the prompt if needed.
3. Keep `hint_type = "canny"` for the first run. Check the edge image before judging the redesign. Other modes need an aligned control image prepared for the selected checkpoint.
4. Keep the seed and edges fixed while changing the style. Save the output separately before another run overwrites `result.jpg`.

The embedded example pair is a record of an earlier experiment with a grayscale guide. The updated default generates a Canny guide. Model downloads require network access. Use the runtime's secret store for any required Hub authentication.

## Revisit the thesis experiments

**GAN training.** The two sections define different generators and discriminators. Work in separate sessions. The facade section expects paired folders under `/content/CMP_facade` with `trainB` and `testB` as source folders and `trainA` and `testA` as targets. Check the pairing before training. The notebook uses Colab paths and external data. Its Drive restore cells require a compatible checkpoint.

**Interior design.** [The diffusion notebook](Interior_Design_Stable_Diffusion.ipynb) records successive prototypes, including SegFormer masks and a final interactive workflow. Review each section's setup separately. Some cells reinstall PyTorch or reference legacy third-party downloads. Verify external weights before use. The training archives and model weights are external to this repository.

## Reading the results

SSIM and PSNR compare the generated facade with one paired target. A plausible alternate design can score poorly. The notebook uses the test folders for validation, so these comparisons are exploratory. For room edits, inspect preservation of geometry separately from style. A generated image cannot establish structural feasibility.

[Notebook checks](check_notebooks.py) run offline with `python check_notebooks.py` from a full checkout. They inspect the three stored notebooks without importing models, executing cells or using a GPU. [GitHub Actions](.github/workflows/notebooks.yml) runs these checks on pushes to main and on pull requests. Keep any private input images outside the repository.

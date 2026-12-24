# Vehicle Orientation Synthetic Dataset Generator

This project generates a clean synthetic image dataset in Blender for vehicle orientation classification from a single image.

The generator renders several dataset sets that differ in one effect at a time (light, camera, ground shadow, or everything together), so the effect of each can be measured. The training pipeline below is still the v0.1 sanity check and works with the first dataset (`generated_dataset/`); it will be adapted to the new sets.

## Project Structure

```text
vehicle_orientation_project/
|-- run.py                       common starter: normalize, data, pause, resume, status
|-- configs/
|   |-- paths.json               Blender and data folder of this computer
|   |-- generation_config.json   settings shared by every set
|   |-- normalization_config.json
|   |-- vehicle_models.csv       type, author and licence of every car
|   |-- backgrounds.json         list of the background panoramas
|   |-- folds.csv                part of every car in each of the 5 folds
|   `-- sets/                    one file per set: which modules are switched on
|-- assets/
|   |-- models/                  downloaded vehicle models (not in the repository)
|   `-- models_normalized/       written by "run.py normalize" (not in the repository)
|-- src/
|   |-- generation/
|   |   |-- normalize_models.py  same size, direction and position for every car
|   |   |-- generate_all.py      renders and inspects every set
|   |   |-- generate_dataset.py  renders one set, car by car
|   |   |-- camera.py            module: random distance and height
|   |   |-- light.py             module: random sun
|   |   |-- shadow.py            module: ground shadow
|   |   |-- blender_scene.py     empty scene and render settings
|   |   |-- model_files.py       finds the model files
|   |   |-- model_utils.py       imports, checks and turns a car
|   |   |-- sampling.py          reproducible random values
|   |   |-- label_utils.py       yaw angle to class name
|   |   |-- metadata_writer.py
|   |   `-- config.py            loads and checks the configs
|   |-- dataset_tools/
|   |   |-- inspect_dataset.py
|   |   `-- make_backgrounds.py  downloads panoramas and cuts background photos
|   |-- training/
|   |   |-- split_dataset.py     5 folds by car
|   |   |-- load_image.py        rendered image to network input, with the modules below
|   |   |-- crop.py              same square crop for synthetic and real images
|   |   |-- background.py        module: photo behind the car
|   |   |-- degradation.py       module: blur, low resolution, noise, JPEG
|   |   |-- occlusion.py         module: inaccurate box, cut-off and covered car
|   |   |-- preview_images.py    contact sheet of the network inputs
|   |   `-- dataset.py, model.py, train.py, evaluate.py, compare_models.py   v0.1
|   `-- project_tools/
|-- tests/
|-- generated_dataset/, splits/, training_runs/   v0.1 data and results
|-- docs/
|-- requirements.txt
`-- README.md
```

## Model Placement

Place vehicle models in:

```text
assets/models/
```

The vehicle models are not part of the repository, because the terms of BlendKit
(formerly BlenderKit) do not allow sharing the raw files. The rendered images are not
committed either. Keep a backup of both.

The 64 cars of the dataset come from BlendKit (Royalty Free or CC0) and Sketchfab
(CC BY 4.0). The author, link and licence of each model are in
`configs/vehicle_models.csv`. The models were modified: same size and direction,
simplified materials, small repairs.

Supported formats are:

- `.glb`
- `.gltf`
- `.fbx`
- `.obj`

## Generating the Data

Set the Blender program and the data folder in `configs/paths.json`. The sets are rendered with Blender 5.2 LTS; do not change the version between sets.

First normalize the new models:

```bash
python run.py normalize
```

This makes every car 4.5 m long, centred and standing on the ground, with its front along Blender `+Y`. The script cannot tell the front from the rear, so check the images in `assets/models_normalized/_checks/`: `*_rear.png` must show the rear of the car, and `*_side.png` a car facing left. If a car is reversed, add its name to `reversed_models` in `configs/normalization_config.json` and run `python run.py normalize --models audi_a7 --overwrite`.

Then render every set:

```bash
python run.py data
```

A small trial with two cars and two sets, in a separate folder:

```bash
python run.py data --models audi_a7 volvo_s90 --sets clean shadow --data-dir E:/JRM-O_trial
```

From another terminal the run can be paused, continued and followed. The car being rendered is always finished first:

```bash
python run.py pause
python run.py resume
python run.py status
```

After a crash or power cut `resume` works too: finished cars are kept, the interrupted one is rendered again.

A set can only be continued with the same settings and Blender version. After changing the generator code, use a new data folder, because the finished cars would not be rendered again.

## Dataset Sets

| Set | Rendered | Difference from `clean` |
|---|---|---|
| `clean` | yes | - |
| `light` | yes | random direction, strength and colour of the sun |
| `camera` | yes | random distance (6-40 m) and height (0.5-3 m) |
| `shadow` | yes | the same lights as in `light`, plus the shadow of the car on the ground |
| `full` | yes | light, camera and shadow together, plus the three effects below |
| `background` | uses `clean` | random photo behind the car |
| `degradation` | uses `clean` | noise, blur, JPEG, low resolution |
| `occlusion` | uses `clean` | covered or cut-off parts |

The last three effects (`load_modules`) are applied when an image is loaded for training, see below.

Every set has the same cars and angles: 32 angle bins, 2 random angles in each, 64 images per car. A random value depends only on the seed, the car, the image index and the module, so any set can be rendered again identically, and new cars do not change the old ones.

The images are RGBA with a transparent background. The lens is chosen so that the longer side of the car fills 75% of the image, therefore the lens and the size in the image carry no information about the angle.

A set is written to `<data_dir>/datasets/<set>/`: `images/<car>/<car>_<index>.png`, `metadata/<car>.csv` (exists only for finished cars), `metadata.csv` (the whole set) and `config.json` (the settings it was made with).

## Orientation Labels

Yaw is the rotation of the car around the vertical axis: `0` = seen from behind, `90` = facing left, `180` = facing the camera, `270` = facing right. The metadata has the exact angle and three labels. The classes are equal sectors centred on the main directions:

- `label_4`: `leaving`, `moving_left`, `approaching`, `moving_right`
- `label_8`: the same, plus `leaving_left`, `approaching_left`, `approaching_right`, `leaving_right`
- `label_16`: `yaw_000.0`, `yaw_022.5`, ... `yaw_337.5`

## Dataset Inspection

`run.py data` inspects every finished set. It can also be started alone:

```bash
python src/dataset_tools/inspect_dataset.py --dataset-dir E:/JRM-O_data/datasets/clean
```

It checks that every image exists and opens, that the car is where the metadata says, that angles and labels are correct, that the classes are equally large, and that there are no repeated or unlisted images. The exit code is `1` if anything is wrong.

## Tests

```bash
python -m pytest
```

## Background Photos

```bash
python src/dataset_tools/make_backgrounds.py
```

Downloads the panoramas listed in `configs/backgrounds.json` from [Poly Haven](https://polyhaven.com) (CC0, 81 files, about 1.4 GB) and cuts 14 photos from each into `<data_dir>/backgrounds/{train,val,test}`. A panorama belongs to only one part.

## Folds

List every car in `configs/vehicle_models.csv` (`;` separated, so Excel opens it) with its type: `compact`, `estate`, `suv`, `van`, `sedan`, `sports`, `classic` or `pickup`. The other columns document the source and licence of the model. When all cars are ready:

```bash
python src/training/split_dataset.py
```

This writes `configs/folds.csv`: every car is in the test part of exactly one of the 5 folds, and the types are spread evenly. Existing folds are not overwritten, because the trained networks belong to them.

## What the Networks See

`load_image.py` cuts a square around the car, 10% larger than the longer side of its box, puts a grey or a photo background behind it, and applies the occlusion and degradation modules of the set. The background of an image is always the same; occlusion and degradation are different in every epoch and are not used in validation and test. Images are never mirrored, because that would swap left and right.

```bash
python src/training/preview_images.py --set full --output preview.png
```

## Training Pipeline v0.1

This is a sanity-check training pipeline, not final research-quality benchmarking.
Its image-level split puts the same car in the training and the test part, so its
results are too good.

Install the training dependencies:

```bash
pip install -r requirements.txt
```

The image-level split of the first dataset is in `splits/`. The script that made it was replaced by the folds above.

Train the supported models:

```bash
python src/training/train.py --model-name resnet18 --dataset-dir generated_dataset --splits-dir splits --output-dir training_runs/resnet18_run_001 --epochs 10 --batch-size 16 --seed 42
python src/training/train.py --model-name mobilenet_v3_small --dataset-dir generated_dataset --splits-dir splits --output-dir training_runs/mobilenet_v3_small_run_001 --epochs 10 --batch-size 16 --seed 42
python src/training/train.py --model-name efficientnet_b0 --dataset-dir generated_dataset --splits-dir splits --output-dir training_runs/efficientnet_b0_run_001 --epochs 10 --batch-size 16 --seed 42
python src/training/train.py --model-name densenet121 --dataset-dir generated_dataset --splits-dir splits --output-dir training_runs/densenet121_run_001 --epochs 10 --batch-size 16 --seed 42
```

Evaluate the supported models:

```bash
python src/training/evaluate.py --model-name resnet18 --dataset-dir generated_dataset --splits-dir splits --checkpoint training_runs/resnet18_run_001/best_model.pt --batch-size 16
python src/training/evaluate.py --model-name mobilenet_v3_small --dataset-dir generated_dataset --splits-dir splits --checkpoint training_runs/mobilenet_v3_small_run_001/best_model.pt --batch-size 16
python src/training/evaluate.py --model-name efficientnet_b0 --dataset-dir generated_dataset --splits-dir splits --checkpoint training_runs/efficientnet_b0_run_001/best_model.pt --batch-size 16
python src/training/evaluate.py --model-name densenet121 --dataset-dir generated_dataset --splits-dir splits --checkpoint training_runs/densenet121_run_001/best_model.pt --batch-size 16
```

Compare the four runs:

```bash
python src/training/compare_models.py --runs training_runs/resnet18_run_001 training_runs/mobilenet_v3_small_run_001 training_runs/efficientnet_b0_run_001 training_runs/densenet121_run_001 --output training_runs/model_comparison.csv
```

Quickly verify model construction and output shape:

```bash
python -c "import torch; from src.training.model import SUPPORTED_MODELS, create_model; x=torch.randn(2,3,224,224); [print(name, create_model(name, num_classes=4, pretrained=False)(x).shape) for name in SUPPORTED_MODELS]"
```

Each model should print:

```text
torch.Size([2, 4])
```

All models use the same split, preprocessing, optimizer, learning rate, batch
size, and epoch count by default so the comparison is fair for this v0.1 check.

## Plotting / Reporting

Generate documentation-friendly PNG figures from existing training, evaluation,
and comparison outputs. Run `compare_models.py` first so
`training_runs/model_comparison.csv` exists.

```bash
python src/project_tools/generate_plots.py --runs training_runs/resnet18_run_001 training_runs/mobilenet_v3_small_run_001 training_runs/efficientnet_b0_run_001 training_runs/densenet121_run_001 --comparison training_runs/model_comparison.csv --output-dir training_runs/figures
```

Figures are saved under:

```text
training_runs/figures/
```

## Project cleanup

Remove generated project artifacts with:

```bash
python src/project_tools/project_clean.py
```

The cleanup utility only removes generated artifacts, but these include the
dataset, the splits and all trained runs. The images are not in Git, so back
them up before running it. It never removes source
code, configs, README, requirements, Git data, or model assets.

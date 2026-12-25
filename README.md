# Vehicle Orientation Synthetic Dataset Generator

This project generates a clean synthetic image dataset in Blender for vehicle orientation classification from a single image.

The generator renders several dataset sets that differ in one effect at a time (light, camera, ground shadow, or everything together), so the effect of each can be measured. Neural networks are then trained on the sets and tested on cars that they have never seen.

## Project Structure

```text
vehicle_orientation_project/
|-- run.py                       common starter: normalize, data, train, test, pause, resume, status
|-- configs/
|   |-- paths.json               Blender and data folder of this computer
|   |-- generation_config.json   settings shared by every set
|   |-- normalization_config.json
|   |-- vehicle_models.csv       type, author and licence of every car
|   |-- backgrounds.json         list of the background panoramas
|   |-- folds.csv                part of every car in each of the 5 folds
|   |-- experiments.json         list of all trainings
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
|   |   |-- make_backgrounds.py  downloads panoramas and cuts background photos
|   |   `-- kitti_crops.py       cuts the cars out of the training half of KITTI
|   |-- training/
|   |   |-- split_dataset.py     5 folds by car
|   |   |-- load_image.py        rendered image to network input, with the modules below
|   |   |-- crop.py              same square crop for synthetic and real images
|   |   |-- background.py        module: photo behind the car
|   |   |-- degradation.py       module: blur, low resolution, noise, JPEG
|   |   |-- occlusion.py         module: inaccurate box, cut-off and covered car
|   |   |-- preview_images.py    contact sheet of the network inputs
|   |   |-- dataset.py           the images of one part of a fold, as the networks get them
|   |   |-- network.py           the 7 networks with fixed ImageNet weights
|   |   |-- train.py             trains one network on one set and fold
|   |   |-- evaluate.py          tests a trained network, saves every prediction
|   |   |-- metrics.py           calculates the results from the predictions
|   |   |-- experiments.py       reads the list of trainings, chooses the learning rates
|   |   |-- train_all.py         trains every network of the list
|   |   |-- evaluate_all.py      tests every trained network
|   |   |-- summarize.py         tables of all test results
|   |   |-- train_kitti.py       trains two networks on real photos
|   |   `-- compare_models.py    v0.1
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
| `full` | yes | light, camera and shadow together, plus background, degradation and occlusion |
| `background` | uses `clean` | random photo behind the car |
| `degradation` | uses `clean` | noise, blur, JPEG, low resolution |
| `occlusion` | uses `clean` | covered or cut-off parts |
| `randomization` | uses `full` | light, camera, shadow and background together, without degradation and occlusion |
| `augmentation` | uses `clean` | degradation and occlusion together |
| `no_background`, `no_degradation`, `no_occlusion` | use `full` | everything except the named effect |

The background, degradation and occlusion (`load_modules`) are applied when an image is loaded for training, see below.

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

## Training

```bash
pip install -r requirements.txt
python src/training/train.py --set full --fold 0 --network resnet18 --classes 4 --learning-rate 1e-4
```

- Networks: `resnet18`, `mobilenet_v3_small`, `efficientnet_b0`, `densenet121`, `resnet50`, `convnext_tiny`, `swin_t`. All start from ImageNet weights, which are downloaded at the first use.
- Classes: 4, 8 or 16, from the same images.
- AdamW, batch size 16, 2 warm-up epochs, then a cosine learning rate. 32 epochs by default (`--epochs`). There is no early stopping, because the learning rate reaches zero only in the last epoch.
- The same command gives the same network again on the same computer.

Every run has its own folder in `<data_dir>/training_runs`, named after its settings:

| File | Content |
|---|---|
| `config.json` | all settings, the class names, and the cars of the three parts |
| `epochs.csv` | loss and accuracy after every epoch |
| `best.pt` | the network of the best validation epoch, the main result |
| `best_32.pt` | the best network of the first 32 epochs, only if a later epoch was better |
| `last.pt` | the network of the last epoch |

A finished run is never overwritten. The folder of an interrupted training ends in `_unfinished`, and is started again from the beginning.

## Evaluation

```bash
python src/training/evaluate.py --run-dir <data_dir>/training_runs/<run> --set full
```

The network gets the test cars of its fold, without occlusion and degradation. Two files are written into the folder of the run: the prediction of every image (`test_full_best.csv`: car, exact yaw, true and predicted class, probability of every class) and the metrics calculated from them (`test_full_best.json`). The main metric is the balanced accuracy, the average of the accuracies of the classes; the others are macro precision and F1, the confusion matrix, and the median angle error between the exact yaw and the middle of the predicted class.

## All Trainings

```bash
python run.py train --epochs 32
python run.py test --epochs 32
```

`configs/experiments.json` lists the trainings in blocks, the most important first. A block contains every combination of its settings. The "learning rates" blocks train every network with four learning rates on fold 0, on the `full` and on the `clean` set; the other blocks use the one with the best validation result (that of `full`, except on `clean`). `run.py test` then tests every chosen network on the `clean` and the `full` set; the best network is the main result, the last one is tested only for comparison. One block trains three networks for 64 epochs, with the learning rates chosen for 32. Three trainings run at the same time, each with 4 image loading processes; this was the fastest on an RTX 4080 with an 8-core processor (`--parallel`, `--workers`).

`run.py pause`, `resume` and `status` work as for the rendering: running trainings are always finished first, finished ones are skipped, and an interrupted one is started again. A failed training is tried once more, then the others continue; its messages are in `<data_dir>/training_runs/logs`. If `run.py` was stopped by force, check that no `train.py` is still running before `resume`.

Three blocks need special options of `train.py`: `--train-cars 15` uses only some of the training cars, `--train-images 960` uses as many images as 15 cars have, but from every car (this separates the number of cars from the number of images), and `--image-split` puts the same cars in every part, to show how much too good the results of such a split are.

```bash
python src/training/summarize.py
```

writes the tables of all test results into `results/synthetic`: every tested network, the average and standard deviation of the folds, accuracy by class, by car and by the distance from the class boundary, confusion matrices, the chosen learning rates, and the differences of two kinds of training with 95% intervals (bootstrap over the 64 cars).

## Real Photos (KITTI)

```bash
python src/dataset_tools/kitti_crops.py
python src/training/train_kitti.py
```

This baseline shows what the same networks reach when they learn from real photos. Download the left color images, the labels and the development kit of the KITTI object benchmark into `<data_dir>/kitti`, as zip files, and the split of Chen et al. into `<data_dir>/kitti/chen_split`. Only the training half of the split is used, because the other half is the final test. About 15% of its images, whole recordings, are the validation part. `train_kitti.py` trains ResNet18 and ResNet-50 with four learning rates, then four more seeds with the best one: 16 trainings in `<data_dir>/training_runs_kitti`. The settings are the same as above, but the loss is weighted by class, and the best epoch is chosen by the balanced accuracy, because most cars in KITTI are seen from the back or the front.

## First Version (v0.1)

`generated_dataset/`, `splits/` and `training_runs/` belong to the first version with 25 cars and 900 images. Its image-level split puts the same car in the training and the test part, so its results are too good. The training code of that version is in the Git history (commit `a7872e6` and before); `compare_models.py` and the plots below still read its results.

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

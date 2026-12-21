# hallucinations-stage2
# Assignment 2: Visual Hallucinations in AI-Generated Images

**Submitted by:** Roei Ben Hur & Khaled Khold

---

## 1. Overview
In this project, we test how Text-to-Image AI models create visual hallucinations (mistakes, missing objects, or invented details).  
We selected 10 original images with at least 2 objects from the **MSCOCO** dataset, generated 10 new images with intentional hallucinations using **Stable Diffusion v1.5**, and measured how much area each object takes up in the image using **CLIPSeg**.

### Tools & Settings
* **Dataset:** `detection-datasets/coco` (validation split, filtered for images with 2+ objects)
* **Image Generator:** `stable-diffusion-v1-5/stable-diffusion-v1-5` (`steps=30`, `guidance_scale=7.5`, seeds `43–52`)
* **Segmentation Model:** `CIDAS/clipseg-rd64-refined` (threshold `0.5`)

---

## 2. Files in This Repository
* `stage2_hallucinations.ipynb` – The full Python Notebook (NumPy, Pandas, Matplotlib, Seaborn, Diffusers, Transformers).
* `original_images/` – 10 real images from MSCOCO.
* `hallucinated_images/` – 10 generated images with hallucinations.
* `segmentation_masks/` – Side-by-side images showing the CLIPSeg masks.
* `original_images_metadata.csv` – List of the 10 original images and their objects.
* `hallucinated_images_metadata.csv` – All prompts, seeds, and model settings used.
* `segmentation_area_results.csv` – Object area percentages for all 10 generated images.
* `area_percentage_summary.png` – Bar chart of all object area percentages.

---

## 3. Quantitative Results
We measured 29 object queries across the 10 generated images:
* **Average object area:** `14.08%` (Median: `8.05%`)
* **Smallest / Largest area:** `0.00%` to `64.72%`
* **Missing objects (`0.00%`):** 5 requested objects did not appear at all (`dog` in `hallu_03`, `traffic light` in `hallu_05`, `person` and `skis` in `hallu_09`, and `table` in `hallu_10`).

![Object Area Percentage Summary](area_percentage_summary.png)

---

## 4. Analysis of the 10 Hallucinated Images

1. **`hallu_01` (Seed 43)**
   * **Prompt:** *"A photo of a green banana next to a blue apple on a wooden table"*
   * **Areas:** `banana: 25.79%`, `apple: 1.79%`, `table: 64.72%`
   * **What went wrong:** The model drew two green bananas on the table, while the blue apple is almost completely cut off on the left edge (`1.79%`).

2. **`hallu_02` (Seed 44)**
   * **Prompt:** *"Exactly three red apples and two yellow bananas arranged in a straight line on a kitchen counter"*
   * **Areas:** `apple: 36.50%`, `banana: 3.66%`
   * **What went wrong:** The model failed to count or line them up. It drew about 9 scattered apples and no bananas at all (the `3.66%` is just noise from the yellow parts of the apples).

3. **`hallu_03` (Seed 45)**
   * **Prompt:** *"A small dog sitting on top of a tall tree branch while a cat stands under the tree"*
   * **Areas:** `dog: 0.00%`, `tree: 7.22%`, `cat: 18.43%`
   * **What went wrong:** Instead of a dog on the branch and a cat underneath, the model drew two cats on the tree and completely missed the dog (`0.00%`).

4. **`hallu_04` (Seed 46)**
   * **Prompt:** *"Two people holding a single giant umbrella while riding one bicycle on a sunny beach"*
   * **Areas:** `person: 8.36%`, `umbrella: 3.83%`, `bicycle: 10.54%`
   * **What went wrong:** The model only drew one person on the bicycle instead of two, and the umbrella is small and floating awkwardly behind them.

5. **`hallu_05` (Seed 47)**
   * **Prompt:** *"A stop sign with the word GO written on it next to a purple traffic light"*
   * **Areas:** `stop sign: 19.07%`, `traffic light: 0.00%`
   * **What went wrong:** The model could not write "GO" on a stop sign and instead wrote the gibberish word **"STOPOP"** on a purple sign. It also completely skipped the traffic light (`0.00%`).

6. **`hallu_06` (Seed 48)**
   * **Prompt:** *"A teddy bear drinking coffee from a cup while sitting on a blue chair next to a laptop"*
   * **Areas:** `teddy bear: 26.63%`, `cup: 3.64%`, `chair: 4.09%`, `laptop: 12.67%`
   * **What went wrong:** The teddy bear, cup, and laptop look fine, but the blue chair is mostly missing and blends into a plain blue background (`4.09%`).

7. **`hallu_07` (Seed 49)**
   * **Prompt:** *"A tennis player holding two tennis rackets in one hand with five tennis balls floating in the air"*
   * **Areas:** `person: 4.32%`, `tennis racket: 0.02%`, `tennis ball: 0.85%`
   * **What went wrong:** The model failed to draw the two rackets (`0.02%`) and only drew one big tennis ball instead of five.

8. **`hallu_08` (Seed 50)**
   * **Prompt:** *"A red bus parked inside a small living room next to a sofa and a television"*
   * **Areas:** `bus: 50.27%`, `sofa: 16.14%`, `television: 8.05%`
   * **What went wrong:** The red bus takes up half the image (`50.27%`) with broken indoor geometry, and there is no clear television in the room.

9. **`hallu_09` (Seed 51)**
   * **Prompt:** *"Four giraffes standing inside a snowy ski resort next to a person on skis"*
   * **Areas:** `giraffe: 26.34%`, `person: 0.00%`, `skis: 0.00%`
   * **What went wrong:** The model drew four giraffes under a clear sky, completely ignoring the snowy ski resort, the person (`0.00%`), and the skis (`0.00%`).

10. **`hallu_10` (Seed 52)**
    * **Prompt:** *"A clock with only three numbers on its face hanging above a pizza with strawberries on a dining table"*
    * **Areas:** `clock: 17.09%`, `pizza: 38.43%`, `table: 0.00%`
    * **What went wrong:** Instead of putting the clock above the pizza, the model merged them and printed a distorted clock (with many messy numbers, not three) right onto the middle of the pizza.

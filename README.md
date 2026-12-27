# Multiplayer interactive world model for air hockey

This is a small reproduction of MIRA (Hu et al., 2026) on a two-player air hockey game. The world model sees the last two seconds and the keys of both players, and generates the next frames for both. There is no game engine: you play inside the model.

**[Play it here in your browser](https://robvangastel.github.io/hockey/)** (75 MB download, runs the quantized version on your own CPU).

![The recorded game and the world model](/assets/rollout.gif?raw=true)

*The world model starts from a real position and gets the same keys as the recorded game. After about a second the puck takes its own path, while the mallets keep following the keys. The unquantized version of the model.*

A codec compresses each pair of frames into a small latent with a frozen DINOv3 encoder (Siméoni et al., 2025; Zheng et al., 2025). A causal diffusion transformer then predicts the next latent with flow matching (Lipman et al., 2023), in one step per latent. In the browser the transformer has 22M parameters and the decoder 10M, about half of the full model. The downloadable weights are the full model, with a 36M transformer.

## Most important data fixes

![A recorded game with the keys of both players](/assets/training_game.gif?raw=true)

*A training game after the codec, with the keys of both players. They let go of the keys now and then, and keep pressing keys after a goal.*

The current dataset has 7,700 training games and 300 test games.In total the games are equal to about 22 hours of gameplay. Seven agents with different styles play the training games. The matches are 40% between two finished agents, 20% against an early version, 30% with random keys mixed in, and 10% against a passive player. Important is that the agent does not stay stuck in certain locations, this will world model performance. Secondly, we added an in-game clock otherwise the agent having no reference of time will constantly indicate time-out. Finally, the fixes we applied to improve the generation quality.

| Problem in the data | Change |
|---|---|
| The recorder stored "no keys" for one second after every goal. The model learned that released keys mean a goal | The pause after a round now contains normal key presses. |
| Every training clip stopped after a goal. The model never saw the next round and played on. | Clips now run on into the next round. |
| The pause was longer than the model's memory, and the keys always changed when the next round started. | The pause lasts 0.4 seconds, and keys change at random moments in it. |
| At 60 frames per second the model saw only the last 0.67 seconds, too short to see the clock move. | The model trains on 20 frames per second and sees 2 seconds. |
| The agents almost never let go of all keys, but people do. | 700 games with release all keys for 0.15 to 2.5 seconds. |
| Nothing on screen showed when a round would end. | A clock next to the score counts down from 20 seconds. |

Some remaining issues in the model:
- **Missed goals.** The goals might be unclear, it will make mistakes in updating the scoreboard, MIRA has similar issues.
- **Slow puck.** In the fifth second the puck moves at 58% of its real speed.

### Effect of the fixes

![Goals and new rounds in the recordings and in the world model](/assets/goals.gif?raw=true)

*Four real goals at half speed. The model takes over half a second before each goal.*

## Results

We measured the compressed model that runs in the browser. It plays 72 test games for five seconds with the recorded keys.

| | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|
| Puck error (px) | 4.6 | 15.0 | 29.6 | 32.7 |
| Mallet error (px) | 2.4 | 5.3 | 8.6 | 12.8 |
| Clock shows the right second | 97% | 92% | 90% | 68% |

Each view is 128 × 160 pixels. The codec alone places the puck 1.3 px from its real position. By five seconds the model has scored a goal of its own in 21 of the 72 games, which restarts the clock. In the other 51 games the clock is right in 92% of the views, and within one second in all of them.

**Action Recoverability Ratio (ARR).** ARR is MIRA's measure of how well the model follows the keys. A small detector on frozen DINOv3 features learns to see which keys were pressed in 0.4 seconds of real play. ARR divides its score on the generated video by its score on the recorded video after the codec. An ARR of 1 means the keys are as visible in the generated game as in the real one.

| 72 test games, 5 seconds | Recorded keys | Another game's keys |
|---|---|---|
| World model | 0.96 (0.95 to 0.97) | 0.94 (0.91 to 0.96) |
| Chance level | 0.83 | 0.83 |

The brackets show the 95% confidence interval. With another game's keys the model can't guess the moves from the frames it has seen, so it has to follow the keys. Chance is high because each key is pressed in 64% to 82% of the 0.4 second windows, so guessing is often right.

## Setup

```bash
conda create --name wm python=3.11
conda activate wm
pip install -e .
```

Download the DINOv3 ViT-S/16 weights from the [DINOv3 repository](https://github.com/facebookresearch/dinov3) and set `dino_weights_dir` in `configs/codec/rae_encoder.yml` to their folder.

Download the [trained weights](https://drive.google.com/file/d/1k0G0Z65jU9-XdfBxMnCmqnJQ6FNX8R_2/view?usp=sharing) and unpack them in the root of the repository, which gives a `weights/` folder with the world model, its codec and the agents. To record games with these agents instead of training your own, add `--league weights/league` to step 2 below. The weights contain DINOv3, so its license (`weights/DINOv3_LICENSE.md`) applies. `Explanation.ipynb` is a walkthrough of the method.

## Usage

Set the data folders in `configs/codec/train.yml` and `configs/world_model/train.yml` first.

```bash
# 1. Train the agents. Run this for each name in configs/ppo/league.yml, in parallel if possible.
python -m tools.agent.train_league --name generalist_s0

# 2. Record the games.
python -m tools.agent.collect --out-dir data/train --num-games 7700 --seed 1 --release-every 3
python -m tools.agent.collect --out-dir data/test --num-games 250 --seed 2 --split test

# 3. Train the codec, world model.
python -m tools.train_codec
python -m tools.train_wm
```

<!-- To play inside the world model in a browser, export a checkpoint and build the site in `web/`:

```bash
python -m tools.export_onnx --checkpoint weights/world_model.pt \
    --data-root data/test --out-dir runs/onnx_web --n-diffusion-steps 1 --noise-level -1 --variants fp32 int8safe
python -m tools.build_web --zip runs/air_hockey_web.zip
python -m http.server 8125 -d web
``` -->

## Citing

```
@misc{2026airhockey_wm,
    title={Multiplayer Interactive World Models for Air Hockey},
    author = {Van Gastel, Rob},
    year={2026}
}
```

## References

Hu, A., Volhejn, V., Rahary, A. R., Mulder, C., Makkar, A., Liao, A., Royer, A., Orsini, M., Jelley, A., Alonso, E., Laurent, F., Norén, F., Swingos, J., Hünermann, J., Rollins, K., Hosseini, L., Cauchois, M. L., Peter, M., de Witte, P., … Pérez, P. (2026). Multiplayer Interactive World Models with Representation Autoencoders (Version 2). arXiv. https://doi.org/10.48550/ARXIV.2607.05352

Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., … Bojanowski, P. (2025). DINOv3 (arXiv:2508.10104). arXiv. https://doi.org/10.48550/arXiv.2508.10104

Zheng, B., Ma, N., Tong, S., & Xie, S. (2025). Diffusion Transformers with Representation Autoencoders (arXiv:2510.11690). arXiv. https://doi.org/10.48550/arXiv.2510.11690

Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling (arXiv:2210.02747). arXiv. https://doi.org/10.48550/arXiv.2210.02747

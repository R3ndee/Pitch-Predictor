# Reading a Pitcher's Mind: Predicting the Next Pitch with Statcast

Rendy Rodriguez, NJIT, Fall 2026 · Code and results: https://github.com/R3ndee/Pitch-Predictor



## 1. Question
Can we predict what type of pitch an MLB pitcher throws next using only what is known before the pitch: the count, inning, score, runners, batter and pitcher handedness, and the earlier pitches of the at-bat? And which pitchers are easiest or hardest to predict? I find this very interesting because as a baseball fan and player myself with aspirations to enter in the sports analytics industry I have been thinking about this for a long time.

## 2. Data
I used MLB Statcast pitch-by-pitch data from Baseball Savant, downloaded with the `pybaseball` library. The regular seasons 2023 and 2024 (1,432,006 pitches) were used for training and 2025 (712,528 pitches) for testing. Each season covers about 860 pitchers and 2,430 games. The runner columns are empty when a base is empty, which I converted to yes/no flags. The pitch type was missing for 0.4% of pitches, and Statcast's rare codes (about 1% of pitches, such as eephus and knuckleball) were dropped. The remaining codes were grouped into six classes: four-seam, sinker, cutter, slider (including sweepers), curveball and changeup (including splitters). Four-seam fastballs are the most common raw pitch (682,285 of about 2.14 million across the three seasons), followed by sinkers and sliders.

## 3. Method
**No leakage.** Every feature is known before the pitch is thrown. Speed, spin and location of the pitch itself are excluded because they are measured after release. I also split the data by season, training on 2023–2024 and testing on 2025, so the model is judged on a future season instead of on random pitches that are mixed with the training ones.

**Features.** Balls, strikes, outs, inning, top/bottom, runners on each base, score difference, same-hand matchup (batter and pitcher), the previous two pitch types, the result of the previous pitch, and each pitcher's overall pitch mix (the share of each pitch type he threw). The pitch mix was computed from the training seasons only. One small caveat: a training pitch is part of its own pitcher's mix, which can make the training score slightly optimistic, but with thousands of pitches per pitcher the effect is tiny and it does not touch the test score.

**Benchmarks.** (1) The main baseline always guesses each pitcher's most common training pitch. (2) A reference baseline always guesses the league's most common pitch. A model is only useful if it beats the first one, since that already uses pitcher identity.

**Models.** Logistic regression and a random forest (100 trees, depth 20, minimum 50 pitches per leaf), with fixed random seeds. I did not tune hyperparameters. I measured accuracy and macro-F1, which averages the F1 score over pitch classes so that rare pitches count as much as fastballs.

## 4. Results
| Model | Accuracy | Macro-F1 |
|---|---|---|
| League-wide most common pitch | 32.0% | 0.081 |
| Per-pitcher most common pitch (main baseline) | 39.3% | 0.276 |
| Logistic regression | 42.0% | 0.340 |
| Random forest | 43.4% | 0.335 |


Knowing the pitcher is worth about 7 points (32.0% to 39.3%). The game situation adds a smaller but consistent gain on top of that: logistic regression is 2.6 points better than the per-pitcher baseline and random forest is 4.1 points better (about a 10% relative improvement). The two models rank differently: random forest wins on accuracy, while logistic regression wins on macro-F1, meaning it handles the rarer pitch types better. The two models are good at differrent things. Random forest has more overall correct guesses, but logistic regression is better at guessing more rare pitches. the uses in models would deppend and what we will use the information for. A batter trying to figure out the next pitch would use logistic regression. A coach trying to make a pitcher less predictable will use random forrest.
**What drives the predictions.** For the random forest, SHAP values (a measure of how much each feature moves a prediction) show that the six pitch-mix features and the same-handedness of batter and pitcher lead by a wide margin (the same-hand feature ranks third, between the four-seam/sinker mix and the slider mix). Far behind them come the number of strikes, the previous pitch and the number of balls (see `results/full/rf_shap_top_features.png`). In the forest's own importance scores, the four-seam share (0.18) and sinker share (0.16) are the largest. In other words, who is throwing matters far more than the situation, although strikes and the previous pitch still carry some signal. SHAP was computed on a random sample of 500 test pitches, so these values are an estimate.

## 5. Pitcher predictability
I ranked the 478 pitchers who threw at least 500 pitches in 2025 in two ways, using the logistic regression model: by plain accuracy, and by lift (the model's accuracy minus that pitcher's baseline accuracy).

- **Most predictable by accuracy:** Tommy Kahnle (85.6%), Tim Hill (82.0%), Kenley Jansen (81.4%), Isaac Mattson (78.5%), Pierce Johnson (72.1%).
- **Least predictable by accuracy:** Dylan Dodd (3.5%), Yohan Ramírez (9.6%), Carlos Vargas (12.7%), José Castillo and Max Fried (both 14.9%).
- **Highest lift:** Sean Manaea (+28.8 points), Ronny Henriquez (+27.7), Jason Adam (+24.2), Huascar Brazobán (+22.3), Hurston Waldrep (+22.0).
- **Lowest lift:** Adrian Morejon (−20.5), Drew Pomeranz (−20.4), Anthony Bender (−19.8), Eric Lauer (−15.3), Louis Varland (−12.0).

The two rankings correlate at −0.31, so they measure different things. Looking at the details shows why:

1. **Accuracy mostly measures how concentrated a pitcher's arsenal is.** The top pitchers, such as Kahnle and Hill, have model accuracy almost identical to their baseline: they throw one pitch so often that even "always guess his usual pitch" works. That says little about reading the situation.
2. **Lift is driven by pitchers whose arsenal changed.** Several of the highest-lift pitchers have a baseline accuracy near zero (Manaea's baseline was 0.0%). That means the pitch the baseline guessed, his most common pitch in 2023–2024, was never thrown in 2025, which points to a change in his pitch mix. I have not checked these pitchers one by one, so this is my interpretation of the numbers and not a verified fact. In these cases the model gains because it uses the situation, but the baseline fails because it is out of date. The lowest-lift pitchers are the opposite: the baseline is strong (up to 77%) and the model cannot match it.

 which of the two rankings you would trust to answer "who is most predictable", and why? I would use accuracy instead of lift in order to identify who is more predictable since it takes into consideration how clustered a pitchers arsenal is. Lift is more for pitchers whose arsenals changed over the years, which makes them unpredictable by nature


## 6. What worked, what didn't, and limitations
- **Worked:** both models beat the per-pitcher baseline on the unseen 2025 season, with a leakage-safe design and a reproducible pipeline (a fresh clone of the repo reproduced the quick run exactly).
- **Modest gains:** the situation adds only 3 to 4 points to what pitcher identity already gives. Predicting a pitch type is hard, and much of it depends on information not in the data (the catcher's call, the pitcher's plan against a specific batter, how a pitch feels that day).
- **Static pitch mix:** the mix is fixed from 2023–2024, so it cannot follow a pitcher who changes his arsenal. An obvious improvement would be to update each pitcher's mix using his most recent games before every pitch.
- **No tuning and one split:** hyperparameters were not tuned, I used a single train/test split, and I did not compute confidence intervals, so small differences (for example logistic regression vs random forest) should not be over-interpreted. The pitcher rankings rest on 500 to 3,000 pitches each.
- **Dropped classes:** rare pitches were removed or merged, so the model does not predict, for example, a knuckleball.
- **Confusion matrices:** Some pitches are similar and sometimes it is hard to notice the difference between them expecially when the ball is hot or thrown badly.

## 7. Working with an AI coding agent
I used Claude to plan the project, write the pipeline and help run and debug it (full log in `ai_log/ai_log.md`). the agent wrote working code quickly and tested it on fake data first; it assumed a baseline definition that I had not approved and I corrected that; it could not download the real data from its own workspace, so the real run happened in Colab; a temporary download error crashed the long run, and the fix was an automatic retry; I had to verify every step myself and understand the code to explain it.

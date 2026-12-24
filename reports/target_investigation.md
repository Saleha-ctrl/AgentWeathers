# Target investigation: precipitation, rain probability, wind speed

All numbers below were computed by `python -m src.training.investigate_targets`.

## 1. Regime statistics per split

R² compares errors with the variance of the target inside the evaluated window. If that window is almost constant, R² explodes to large negative values even when absolute errors are tiny.

| split      | from       | to         |   rain_hours(>0.1mm) |   rain_frac_% |   precip_target_var |   rain_prob_mean_% |   wind_speed_std |   temp_mean |
|:-----------|:-----------|:-----------|---------------------:|--------------:|--------------------:|-------------------:|-----------------:|------------:|
| train      | 2026-05-27 | 2026-09-27 |                  297 |          9.99 |         0.76769     |              18.03 |             3.36 |        31.1 |
| validation | 2026-09-28 | 2026-10-25 |                   34 |          5.34 |         0.147027    |               7.39 |             2.89 |        25.6 |
| test       | 2026-10-26 | 2026-11-21 |                    1 |          0.16 |         0.000156592 |               0.79 |             2    |        21.8 |

## 2. Does the predicted rain probability help predict actual rain? (validation)

Outcome = observed precipitation > 0.1 mm at the target hour. `rain_probability` itself is Open-Meteo's *forecast* value (not an observation), so this check compares it with what actually happened. Skill > 0 means better than always predicting the training base rate.

| forecast                                   |   brier |   skill_vs_base_rate |   events |   samples |
|:-------------------------------------------|--------:|---------------------:|---------:|----------:|
| climatological base rate                   |  0.0527 |               0      |      816 |     15288 |
| persistence (predicted rain_probability)   |  0.0685 |              -0.3007 |      816 |     15288 |
| ridge (predicted rain_probability)         |  0.0511 |               0.0297 |      816 |     15288 |
| random_forest (predicted rain_probability) |  0.0536 |              -0.0167 |      816 |     15288 |

## 3. Rolling-origin cross-validation (4 expanding folds over the whole record)

Fold test windows differ in weather regime (monsoon vs. dry autumn), so the spread between folds is itself a finding.

| target           | model              |   mean_mae |   mean_rmse |   std_mae |   std_rmse |
|:-----------------|:-------------------|-----------:|------------:|----------:|-----------:|
| precipitation    | hourly_climatology |     0.2133 |      0.4819 |    0.0664 |     0.2693 |
| precipitation    | persistence        |     0.1317 |      0.5923 |    0.1204 |     0.4619 |
| precipitation    | random_forest      |     0.1513 |      0.443  |    0.1116 |     0.3172 |
| precipitation    | ridge              |     0.1457 |      0.4351 |    0.1154 |     0.32   |
| precipitation    | seasonal_naive_24h |     0.1241 |      0.5774 |    0.1024 |     0.4294 |
| rain_probability | hourly_climatology |    17.4485 |     20.7436 |    1.2817 |     2.8984 |
| rain_probability | persistence        |    10.5525 |     19.487  |    7.6166 |    10.2085 |
| rain_probability | random_forest      |    11.3312 |     16.0548 |    6.5326 |     7.4515 |
| rain_probability | ridge              |     9.7262 |     14.9875 |    6.3661 |     7.4956 |
| rain_probability | seasonal_naive_24h |    10.2105 |     19.0997 |    6.04   |     8.9856 |
| wind_speed       | hourly_climatology |     2.3695 |      2.9465 |    0.1158 |     0.163  |
| wind_speed       | persistence        |     2.4299 |      3.2733 |    0.2418 |     0.4264 |
| wind_speed       | random_forest      |     1.8887 |      2.5093 |    0.2465 |     0.3666 |
| wind_speed       | ridge              |     1.9024 |      2.5283 |    0.221  |     0.3422 |
| wind_speed       | seasonal_naive_24h |     2.4602 |      3.3405 |    0.1944 |     0.4433 |

Folds won (lowest MAE):

| target           | model              |   folds_won_on_mae |
|:-----------------|:-------------------|-------------------:|
| precipitation    | persistence        |                  3 |
| precipitation    | seasonal_naive_24h |                  1 |
| rain_probability | persistence        |                  1 |
| rain_probability | ridge              |                  2 |
| rain_probability | seasonal_naive_24h |                  1 |
| wind_speed       | random_forest      |                  2 |
| wind_speed       | ridge              |                  2 |

## 4. Interpretation

* **Precipitation** is zero-inflated and bursty; the test window contains almost no rain, so R² there is not meaningful. MAE rewards predicting 0, so selection uses RMSE for this target.
* **Rain probability** targets are provider-forecast values. A model built only from past observations cannot reproduce numerical-weather-prediction guidance; see the Brier skill table for real rain skill.
* **Wind speed**: lag-24 h autocorrelation is 0.30 (temperature: 0.92, humidity: 0.87), so there is little persistent signal 24 h ahead and R² stays near zero for every candidate. The ML model reduces MAE versus baselines but should not be presented as a skilful forecast.
* For operational use, the Open-Meteo provider forecast is shown beside the ML forecast; its accuracy cannot be verified offline here and is evaluated over time via the forecast log (`src/monitoring/performance.py`).
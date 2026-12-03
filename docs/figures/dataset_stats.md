### Images and boxes per split and class

| split | sequences | images | boxes | car | bus | van | truck | dropped (ignore) |
|---|---|---|---|---|---|---|---|---|
| train | 50 | 6861 | 48386 | 40615 | 2783 | 4665 | 323 | 2294 |
| val | 10 | 1368 | 10710 | 9232 | 518 | 925 | 35 | 460 |
| test | 40 | 5625 | 63323 | 51596 | 6548 | 3549 | 1630 | 5055 |

### Sequences per weather condition

| split | cloudy | night | rainy | sunny |
|---|---|---|---|---|
| train | 16 | 13 | 8 | 13 |
| val | 3 | 3 | 2 | 2 |
| test | 11 | 12 | 9 | 8 |

### Images per weather condition

| split | cloudy | night | rainy | sunny |
|---|---|---|---|---|
| train | 2689 | 1905 | 1059 | 1208 |
| val | 512 | 383 | 302 | 171 |
| test | 1283 | 1851 | 1292 | 1199 |

### Box height in pixels

| split | 10% | 50% | 90% | max | share < 32 px |
|---|---|---|---|---|---|
| train | 27.7 | 51.1 | 118.3 | 424.8 | 18.4% |
| val | 26.6 | 50.1 | 120.5 | 401.0 | 21.7% |
| test | 28.7 | 51.1 | 119.7 | 472.8 | 17.7% |

![Dataset statistics](figures/dataset_stats.png)

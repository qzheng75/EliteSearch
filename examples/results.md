## Hard Examples

| Condition | Mean E_hull | Median E_hull | Stable <=0.1 | Unique /120 | SUN /120 |
|---|---:|---:|---:|---:|---:|
| `no_negative` | 0.1129 | 0.0977 | 50.8% | 86 | 30 |
| `pos+neg` | 0.1197 | 0.0981 | 50.6% | 99 | 38 |
| `random` | 0.1482 | 0.1280 | 40.7% | 83 | 29 |

## Relax Stage

| Condition | Mean E_hull | Median E_hull | Stable <=0.1 | Unique /120 | SUN /120 |
|---|---:|---:|---:|---:|---:|
| `post_only` | 0.1206 | 0.0999 | 50.0% | 95 | 35 |
| `pre_only` | 0.1519 | 0.1080 | 42.5% | 114 | 45 |
| `pre_post` | 0.1089 | 0.0907 | 51.8% | 121 | 45 |

## K Classes

| Condition | Mean E_hull | Median E_hull | Stable <=0.1 | Unique /120 | SUN /120 |
|---|---:|---:|---:|---:|---:|
| `k=1` | 0.0932 | 0.0570 | 75.8% | 77 | 42 |
| `k=1_no_cluster` | 0.1200 | 0.0749 | 70.8% | 64 | 35 |
| `k=4` | 0.1077 | 0.0946 | 59.2% | 98 | 47 |
| `k=4_no_cluster` | 0.1279 | 0.1011 | 49.2% | 96 | 37 |
| `k=8` | 0.1046 | 0.0904 | 63.2% | 98 | 54 |
| `k=8_no_cluster` | 0.1258 | 0.0916 | 59.3% | 88 | 39 |
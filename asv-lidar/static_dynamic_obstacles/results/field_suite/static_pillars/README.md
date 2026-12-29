# Field cases with thinner static obstacles (2026-12-28)

`pillar_cases.py` runs the ten field cases that have static obstacles (`medium_1` to `hard_5`) with
square obstacles of another side length on the same marks: 10 seeds per case, both ships from rest with
the release offsets of `both_from_rest/`, deployed policy, safety layer off, target seen as its full
simulated hull. The cases and offsets were fixed with 1 m obstacles.

| Side | Goal | Cases below 9 of 10 |
| --- | --- | --- |
| 1.0 m (training and Paper 2 size) | 98/100 | none |
| 0.4 m | 84/100 | `hard_4` 2, `medium_3` 6, `hard_2` 6 |
| 0.35 m | 82/100 | `hard_4` 3, `hard_2` 6, `medium_3` 7, `medium_4` 8 |

`hard_4` and `medium_3` fail by hitting a static obstacle, `hard_2` by hitting the target. The policy was
trained with obstacles of 0.85 to 1.05 m. The width of the July 2026 obstacles is not confirmed: Paper 2
gives a footprint of about 1 m by 1 m, its field photo suggests less.

**Decided 2026-12-28:** the bridge draws a 1 m square around each static pillar it finds, whatever the pillar's
width, by the same step as the target's hull (B-4).

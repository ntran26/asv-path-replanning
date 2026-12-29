# Field cases with obstacles that show up late (2026-12-28)

`late_cases.py` runs the 15 field cases, 10 seeds each, with obstacles that enter the scan only within a
given range: static obstacles then stay (as the drawn 1 m squares do), the target is in the scan only while
in range. Both ships from rest, 1 m obstacles, full target hull, deployed policy, safety layer off.
`summary.py` writes `summary.txt`.

| Static from | Target from | Easy (no static) | Medium and hard | Hits on the target / static, medium and hard |
| --- | --- | --- | --- | --- |
| always | always | 48/50 | 98/100 | 0 / 2 |
| 8 m | 8 m | 46/50 | 96/100 | 0 / 4 |
| always | 6 m | 47/50 | 97/100 | 0 / 3 |
| 6 m | always | 48/50 | 85/100 | 13 / 2 |
| 6 m | 6 m | 47/50 | 74/100 | 25 / 1 |
| 4.5 m | always | 48/50 | 78/100 | 5 / 17 |

At 6 m the losses are in the layout L3: `hard_2` 0/10 and `hard_3` 5/10 with only the static obstacles late,
and 0/10, 0/10 and `hard_1` 5/10 with the target late too. The other cases keep 9/10 or 10/10.

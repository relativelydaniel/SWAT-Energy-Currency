# SWAT EC — SYSTEM ARCHI

> **Status convention:** This document separates current implementation from proposed architecture. A component marked planned/recommended is not a claim that it already exists.

Current Architecture:

```text
UNCOMTRADE
     ↓
WBI / DBnomics
     ↓
Python ETL/LT
     ↓
PostgreSQL / DBeaver
     ↓
Analytical Engine
     ↓
 ┌───┴────────┐
 ↓            ↓
Statistics   ML
 ↓            ↓
 └────┬───────┘
      ↓
Scenario / Game Theory
      ↓
Plotly / Streamlit
      ↓
Cloudflare Website
```

### TES output (Stats)

**Grain:** country × year × energy product.

Current constructed measure:

```
TES = 100 × (bilateral imports from China + bilateral exports to China) / GDP
```

Interpretation: **bilateral energy trade intensity relative to GDP**. It is not by itself energy dependency, independence, domestic energy access, affordability, distribution or equity; derived from Trade Dependency Index

Safeguards:

- Trade values and GDP must use comparable currency units and compatible nominal/real definitions.
- Report imports, exports, net imports and combined gross trade alongside TES.
- Distinguish observed zero trade from unreported/unavailable trade.
- Validating one GDP value per country-year and a positive denominator.
- Document that the selected HS codes do not represent the entirety of national energy systems.

### TES output (Stats)

**Grain:** country × year × energy product.

Current constructed measure:

```
TES = 100 × (bilateral imports from China + bilateral exports to China) / GDP
```

Interpretation: **bilateral energy trade intensity relative to GDP**. It is not by itself energy dependency, independence, domestic energy access, affordability, distribution or equity; derived from Trade Dependency Index

Safeguards:

- Trade values and GDP must use comparable currency units and compatible nominal/real definitions.
- Report imports, exports, net imports and combined gross trade alongside TES.
- Distinguish observed zero trade from unreported/unavailable trade.
- Validate one GDP value per country-year and a positive denominator.
- Document that the selected HS codes do not represent the entirety of national energy systems.
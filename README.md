# ✈️ Airline Overbooking ML Project

A full end-to-end Machine Learning project that models how airlines use statistics, psychology, and optimization to overbook flights profitably — and builds the same system from scratch.

---

## 📌 Project Overview

Airlines sell more tickets than seats because statistically, a percentage of passengers always no-show. This project reverse-engineers that system by building:

- A **no-show prediction model** (per passenger)
- An **overbooking optimization engine** (how many extra tickets to sell)
- A **simulation + backtesting engine** (test against fake historical flights)
- An **exploratory data analysis** dashboard with visualizations

> Built as a real-world ML product — not just a notebook exercise.

---

## 🧠 The Core Idea

An airline seat is a **perishable asset**. Once a flight takes off with an empty seat, that revenue is gone forever. So airlines gamble:

- They model the probability each passenger no-shows
- They sell extra tickets based on that probability
- When everyone shows up, they offer compensation (vouchers, hotel, meals)
- The profit from extra ticket sales far exceeds the occasional compensation payout

---

## 📁 Project Structure

```
airline_overbooking/
│
├── 01_data_generation.ipynb     # Generate synthetic flight + passenger data
├── 02_eda.ipynb                 # Exploratory Data Analysis + visualizations
├── 03_ml_model.ipynb            # No-show prediction model (coming soon)
├── 04_optimization.ipynb        # Overbooking optimization engine (coming soon)
├── 05_simulation.ipynb          # Simulation + backtesting engine (coming soon)
│
├── passengers_full.csv          # 50,000 passenger booking records
├── flights.csv                  # 500 flight records
│
├── plot_01_noshowrate.png        # Overall no-show rate pie chart
├── plot_02_by_class.png          # No-show rate by ticket class
├── plot_09_backtest.png          # Backtesting results
├── plot_09_importance.png        # Feature importance chart
│
└── README.md
```

---

## 🗂️ Dataset — 16 Features

### Identity Columns
| Column | Description |
|---|---|
| `passenger_id` | Unique ID per passenger |
| `flight_id` | Which flight they're on |

### Passenger Columns
| Column | Description |
|---|---|
| `age` | 18–80, normal distribution around 38 |
| `frequent_flyer` | 1 = loyalty member, 0 = not |
| `group_size` | Traveling alone or with others |

### Booking Columns
| Column | Description |
|---|---|
| `ticket_class` | Economy / Business / First |
| `days_in_advance` | How early they booked |
| `refundable_ticket` | 1 = can cancel free, 0 = locked in |
| `ticket_price` | $49 to $1200 |

### Flight Columns
| Column | Description |
|---|---|
| `route_type` | Business / Vacation / Mixed city |
| `season` | Peak / Regular / Off season |
| `day_of_week` | 0 = Monday to 6 = Sunday |
| `departure_hour` | 6am to 8pm |
| `total_seats` | 120 to 220 seats on plane |

### Target Columns
| Column | Description |
|---|---|
| `no_show_prob` | Actual probability of no-show (calculated) |
| `no_show` | **1 = didn't show up, 0 = showed up** ← This is what ML will learn to predict |

---

## 🔬 No-Show Probability Logic

Each passenger gets a no-show probability based on their profile (mimicking real airline models):

- **Business class** → lower no-show (-6%)
- **First class** → even lower (-8%)
- **Refundable ticket** → higher no-show (+10%)
- **Frequent flyer** → lower no-show (-5%)
- **Booked far in advance** → higher no-show (+7%)
- **Early morning flight** → higher no-show (+6%)
- **Business route** → lower no-show (-4%)
- **Peak season** → lower no-show (-5%)
- **Group traveler** → lower no-show (-4%)

Final probability clamped between **1% and 60%** to stay realistic.

---

## 📊 Key Results (Phase 1 & 2)

- ✅ **No-show rate: ~14.3%** (real airlines see 12–18% — our data is solid)
- ✅ 50,000 passenger records generated
- ✅ 500 flight records generated
- ✅ EDA visualizations completed

---

## 🗺️ Full Project Roadmap

| Phase | What's Built | Resume Value |
|---|---|---|
| ✅ Phase 1 | Synthetic dataset (flights + passengers) | Low alone |
| ✅ Phase 2 | EDA + visualizations | Medium |
| 🔄 Phase 3 | No-show prediction ML model | High |
| 🔄 Phase 4 | Overbooking optimization engine | Very High |
| 🔄 Phase 5 | Simulation + backtesting | Very High |
| 🔄 Phase 6 | Deployed Streamlit app | Extremely High |

---

## 🤖 The ML Problems Being Solved

### 1. No-Show Prediction Model
- **Input:** passenger data, route, season, booking class, weather
- **Output:** P(no-show) per passenger

### 2. Overbooking Optimization Model
- **Input:** no-show probabilities, seat count, fare classes, compensation costs
- **Output:** how many extra tickets to sell

### 3. Dynamic Pricing Model *(related)*
- **Input:** current bookings, time-to-departure, demand signals
- **Output:** optimal ticket price right now

---

## 🧪 Tech Stack

- **Python 3**
- **Pandas** — data manipulation
- **NumPy** — numerical operations
- **Matplotlib / Seaborn** — visualizations
- **Scikit-learn** — ML models *(Phase 3+)*
- **Jupyter Notebook** — development environment

---

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/sephalicoder/airline-overbooking-ml.git
cd airline-overbooking-ml

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# Launch Jupyter
jupyter notebook
```

Run notebooks in order: `01` → `02` → `03` → ...

---

## 👤 Author

**sephalicoder**  
Built from scratch as a real end-to-end ML product.

---

## 📄 License

MIT License — free to use and learn from.

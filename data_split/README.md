# Common Data Split

This folder contains the random data split used by all models, so that every model is trained, validated and tested on the same days.

## Files

| File | Content |
|---|---|
| `data_split_30_days.csv` | Split into blocks of 30 days |
| `data_split_60_days.csv` | Split into blocks of 60 days |
| `data_split_90_days.csv` | Split into blocks of 90 days |
| `data_split.py` | Code that creates the tables |

Each table has one row per day. `block` is the number of the block, and the columns `seed_42`, `seed_1`, `seed_2`, `seed_3`, `seed_4`, `seed_21` and `seed_78` show whether the day belongs to `train`, `validation` or `test` for this seed. The tables contain only dates, no prices.

## How to use the split

Merge the table with your own daily data by date and select one seed:

```python
import pandas as pd

split = pd.read_csv("data_split_30_days.csv", parse_dates=["date"])
data = my_data.merge(split, on="date")    # my_data needs a "date" column

seed = 42
train = data[data[f"seed_{seed}"] == "train"]
validation = data[data[f"seed_{seed}"] == "validation"]
test = data[data[f"seed_{seed}"] == "test"]
```

Repeat the training and the test for every seed and report the average over all seeds.

## Block lengths

| Block length | Blocks | Train | Validation | Test |
|---|---|---|---|---|
| 30 days | 109 | 65 | 22 | 22 |
| 60 days | 54 | 32 | 11 | 11 |
| 90 days | 36 | 22 | 7 | 7 |

Every set should contain calm and volatile periods. The blocks were grouped into low, medium and high volatility, based on the average of Bitcoin, Ethereum, Litecoin and Monero. With 30 and 60 days, every set contains all three groups for all seeds. With 90 days, seed 1 has no low-volatility block in the test set and seed 2 has none in the validation set.

## Important

- **Keep the order of the days inside a block.** Two neighbouring blocks can belong to different sets, so sequences should not continue from one block to the next.
- **Check features that look back in time.** At the start of a test block, a feature such as a 30-day volatility still uses days of the previous block, which may be a training block.
- **Use the validation set for all choices** and the test set only for the final result.

## How to change the settings

Change the dates, block lengths, shares or seeds at the top of `data_split.py` and run:

```
python data_split.py
```

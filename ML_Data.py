import pandas as pd

df = pd.read_csv("results/raw/pi_rt_log.csv")

# remove the second simulation lap in the csv
df = df.drop(index = range(1500, 3000))

print(df.head())
print(df.columns.tolist())
print(df.isna().sum())
print('rows: ', len(df))
print('sequence logged iterations: ', df.loc[df["seq"].last_valid_index(), "seq"])
print('Clean cycle order: ', bool(len(df) == (df.index[-1] + 1)))

# convert s values into ms
df["t_sim_ms"] = df["t_sim"] * 1000 # simulation time
df = df.drop(columns=["t_sim"])
df["dt_sim_ms"] = df["dt_sim"] * 1000 # simulation time change
df = df.drop(columns=["dt_sim"])
df["recv_wall_time_ms"] = df["recv_wall_time"] * 1000 #  unix real time upon receival
df = df.drop(columns=["recv_wall_time"])
df["send_wall_time_ms"] = df["send_wall_time"] * 1000 #  unix real time upon sending
df = df.drop(columns=["send_wall_time"])
df["dt_wall_ms"] = df["dt_wall"] * 1000 #  unix real time change
df = df.drop(columns=["dt_wall"])

# create features dataframe
columns=['curr_err', 'last_compute_ms', 'last_loop_latency_ms', 'last_injected_load_ms', 'last_dt_wall_ms']
ml_df = pd.DataFrame(columns=columns)

# build features from logged dataframe
ml_df['curr_err'] = df["err"]
ml_df['last_compute_ms'] = df['compute_ms'].shift(1)
ml_df['last_loop_latency_ms'] = df['loop_latency_ms'].shift(1)
ml_df['last_injected_load_ms'] = df['injected_load_ms'].shift(1)
ml_df['last_dt_wall_ms'] = df['dt_wall_ms'].shift(1)

# insert a label column
deadline = 10 # ms
ml_df['late_next'] = (df['loop_latency_ms'] > deadline).astype(int)
ml_df['late_next'] = ml_df['late_next'].shift(-1)

# remove any unusable rows
ml_df = ml_df[ml_df.columns].dropna().reset_index(drop=True)

print(ml_df.head())
print('Count of instances over the deadline: ', sum(ml_df['late_next'] == 1))

# save full data
ml_df.to_csv('results/processed/ml_dataset.csv', index=False)

# set data splits limits
n = len(ml_df)
train_end = int(n*0.70)
val_end = int(n*0.85)

# split data
train_df = ml_df.iloc[:train_end]
val_df = ml_df.iloc[train_end:val_end]
test_df = ml_df.iloc[val_end:]

# save split datasets
train_df.to_csv('results/processed/train.csv', index=False)
val_df.to_csv('results/processed/val.csv', index=False)
test_df.to_csv('results/processed/test.csv', index=False)

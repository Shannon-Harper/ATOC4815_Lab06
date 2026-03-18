import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

url = "https://sundowner.colorado.edu/weather/atoc1/wxobs20051004.txt"

print("Imports loaded. URL set.")

df = pd.read_fwf(url, header=[0, 1], skiprows=[2])

date_col = [c for c in df.columns if c[1] == "Date"][0]
time_col = [c for c in df.columns if c[1] == "Time"][0]

print("Columns detected:")
print(df.columns[:10])

display(df.head())

t = (
    df[time_col]
    .astype(str)
    .str.strip()
    .str.replace(r"a$", "AM", regex=True)
    .str.replace(r"p$", "PM", regex=True)
)

dt = pd.to_datetime(
    df[date_col].astype(str).str.strip() + " " + t,
    format="%m/%d/%y %I:%M%p",
    errors="coerce",
)

df["datetime"] = dt

date0 = df[("datetime", "")].iloc[0].date()

display(df[["datetime"]].head())

wind_speed = df[("Wind", "Speed")]
wind_dir   = df[("Wind", "Dir")]
temp       = df[("Temp", "Out")]

wind_s = wind_speed.rolling(window=9, center=True).mean()
temp_s = temp.ewm(span=12, adjust=False).mean()

display(pd.DataFrame({"raw": wind_speed.head(10), "smooth": wind_s.head(10)}))
display(pd.DataFrame({"raw": temp.head(10), "smooth": temp_s.head(10)}))

dir_map = {
    "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5,
    "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5,
    "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5,
    "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5
}

wind_dir_deg = wind_dir.map(dir_map)


plt.figure(figsize=(18, 7))

ax1 = plt.gca()

ax1.plot(df[("datetime", "")], wind_s, color="#ffb000", linewidth=2.5, label="Wind Speed (mph)", zorder=1)
ax1.set_ylabel("Wind Speed (mph)", color="black")
ax1.tick_params(axis="y", labelcolor="black")

sc = ax1.scatter(
    df[("datetime", "")],
    wind_s,
    c=wind_dir_deg,
    cmap="inferno",
    s=55,
    marker="D",
    alpha=0.9,
    edgecolor="black",
    linewidth=0.3,
    label="Wind Direction (°)",
    zorder=3
)

cbar = plt.colorbar(sc)
cbar.set_label("Wind Direction")

cbar.set_ticks([0, 45, 90, 135, 180, 225, 270, 315])
cbar.set_ticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])

ax2 = ax1.twinx()
ax2.plot(df[("datetime", "")], temp_s, color="#bc3754", linewidth=2.5, label="Temperature (°F)", zorder=1)
ax2.set_ylabel("Temperature (°F)", color="black")
ax2.tick_params(axis="y", labelcolor="black")

plt.title("ATOC Weather Station — 2005 — Boulder, CO — Wind Speed, Wind Direction, and Temperature", pad=20)

lines = ax1.get_lines() + ax2.get_lines() + [sc]
labels = [l.get_label() for l in lines]
plt.legend(lines, labels, loc="upper left", frameon=False)

fig = plt.gcf()
fig.supxlabel("Time (Date and Local MDT 24hr)", ha="center")

plt.grid(alpha=0.25)
plt.show()


# %%

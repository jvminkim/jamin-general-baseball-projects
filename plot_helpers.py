import matplotlib.pyplot as plt
import numpy as np

# Names and colors for Statcast pitch types, close to the ones Baseball Savant uses
PITCH_TYPES = {
    "FF": ("Four-seam", "#D22D49"), "SI": ("Sinker", "#FE9D00"), "FC": ("Cutter", "#933F2C"),
    "CH": ("Changeup", "#1DBE3A"), "FS": ("Splitter", "#3BACAC"), "FO": ("Forkball", "#55CCAB"),
    "SC": ("Screwball", "#60DB33"), "SL": ("Slider", "#EEE716"), "ST": ("Sweeper", "#DDB33A"),
    "SV": ("Slurve", "#93AFD4"), "CU": ("Curveball", "#00D1ED"), "KC": ("Knuckle curve", "#6236CD"),
    "CS": ("Slow curve", "#0068FF"), "KN": ("Knuckleball", "#3C44CD"),
}
OTHER = ("Other", "#999999")

# Default plot heights in inches. Side-by-side figures get shrunk to fit the window, so they start taller.
HEIGHT = 4.5
HEIGHT_BOTH = 6

# Accepted values for batter_hand
BATTER_HANDS = {"all": "all", "both": "both", "l": "L", "lefty": "L", "r": "R", "righty": "R"}


class plot_helpers:
    """Pitch plots that work on any Statcast dataframe.

        from plot_helpers import plot_helpers
        plot_helpers().plot_movement(df)
    """

    def plot_movement(self, df, batter_hand="all", title=None, max_rows=8000, height=None, ax=None):
        """Scatter of movement in inches, colored by Statcast pitch type. Returns the axes.

        df: any Statcast rows, with pfx_x and pfx_z as Statcast has them.
        batter_hand: "all" for every batter, "lefty" or "righty" for one side, or "both" for two plots
            side by side, lefties on the left. "both" returns the two axes.
        title: text above the plot. None uses the pitcher's name if there is only one.
        max_rows: pitches drawn, sampled at random. More than about 10,000 gets hard to read.
        height: height of the plot in inches. None uses HEIGHT, or HEIGHT_BOTH for "both".
        The axes always cover the same range, so plots of different pitchers can be compared.
        Lefties are mirrored here, so do not run flip_lefties() first.
        """
        hand = self._hand(batter_hand)
        height = height or (HEIGHT_BOTH if hand == "both" else HEIGHT)
        if hand == "both":
            _, axes = plt.subplots(1, 2, figsize=(2.8 * height, height), layout="constrained")
            for side, side_ax in zip("LR", axes):
                self.plot_movement(df, side, title, max_rows, ax=side_ax)
            return axes

        d, versus = self._facing(df, hand)
        d = d.dropna(subset=["pfx_x", "pfx_z"])
        if d.empty:
            raise ValueError(f"no pitches with movement data to plot{versus}")
        if title is None:
            one = d["pitcher"].nunique() == 1
            title = d["player_name"].iloc[0] if one else "Pitch movement"
        total = len(d)
        d = d.sample(min(max_rows, total), random_state=42)

        # Savant's pfx_x is in feet from the catcher's view, where a righty's arm side is negative
        x = d["pfx_x"].astype(float).to_numpy() * -12 * np.where(d["p_throws"] == "R", 1, -1)
        y = d["pfx_z"].astype(float).to_numpy() * 12
        kind = np.array([PITCH_TYPES.get(p, OTHER) for p in d["pitch_type"]])
        names, colors = kind[:, 0], kind[:, 1]

        if ax is None:
            _, ax = plt.subplots(figsize=(1.4 * height, height), layout="constrained")
        ax.axhline(0, color="#a0a0a0", lw=3, zorder=0.8)
        ax.axvline(0, color="#a0a0a0", lw=3, zorder=0.8)
        # All points in one call, in random order, so no pitch type is drawn on top of the others
        few = len(d) < 3000
        ax.scatter(x, y, c=colors, s=32 if few else 14, alpha=0.7 if few else 0.55,
                   linewidths=0.3, edgecolors="#444444")
        shown, counts = np.unique(names, return_counts=True)
        for i in np.argsort(-counts):
            share = counts[i] / len(d)
            ax.scatter([], [], color=colors[names == shown[i]][0], s=50, linewidths=0.3, edgecolors="#444444",
                       label=f"{shown[i]} " + ("<1%" if share < 0.01 else f"{share:.0%}"))

        ax.set_xlim(-25, 25)
        ax.set_ylim(-25, 25)
        ax.set_xticks(range(-20, 21, 10))
        ax.set_yticks(range(-20, 21, 10))
        ax.set_aspect("equal")
        ax.set_xlabel("Horizontal movement (in), arm side is right")
        ax.set_ylabel("Induced vertical movement (in)")
        note = f"{total:,} pitches" if len(d) == total else f"{len(d):,} of {total:,} pitches"
        ax.set_title(f"{title}{versus} ({note})", loc="left")
        ax.grid(color="#e7e7e7", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        return ax

    def savant_movement_plot(self, df, batter_hand="all", proportional=True, min_usage=0.01, height=None, fig=None):
        """Savant-style movement profile for one pitcher: one circle per pitch type at its average movement.

        df: one pitcher's pitches, such as the output of filter_df(). The title shows the seasons included.
        batter_hand: "all" for every batter, "lefty" or "righty" for one side, or "both" for two plots
            side by side, lefties on the left. "both" returns the two axes.
        proportional: True sizes each circle by usage. False makes them all the same size.
        min_usage: pitch types thrown less often than this are left out.
        height: height of the plot in inches. None uses HEIGHT, or HEIGHT_BOTH for "both".
        fig: an existing figure or subfigure to draw in. None makes a new one.
        Seen from the pitcher's side like Savant, so a righty's arm side is right and a lefty's is left.
        Lefties are not mirrored, so do not run flip_lefties() first. Returns the axes.
        """
        hand = self._hand(batter_hand)
        height = height or (HEIGHT_BOTH if hand == "both" else HEIGHT)
        if hand == "both":
            fig = fig or plt.figure(figsize=(2 * max(0.8 * height, 5.8), height), layout="constrained")
            return [
                self.savant_movement_plot(df, side, proportional, min_usage, height, side_fig)
                for side, side_fig in zip("LR", fig.subfigures(1, 2))
            ]

        d, versus = self._facing(df, hand)
        d = d.dropna(subset=["pitch_type", "pfx_x", "pfx_z"])
        if d.empty:
            raise ValueError(f"no pitches with movement data to plot{versus}")
        if d["pitcher"].nunique() > 1:
            raise ValueError("savant_movement_plot needs one pitcher; use filter_df() first")

        d = d.assign(
            x=d["pfx_x"].astype(float) * -12, y=d["pfx_z"].astype(float) * 12, mph=d["release_speed"].astype(float)
        )
        pitches = d.groupby("pitch_type").agg(
            n=("x", "size"), x=("x", "mean"), y=("y", "mean"), mph=("mph", "mean")
        )
        pitches["usage"] = pitches["n"] / len(d)
        pitches = pitches[pitches["usage"] >= min_usage].sort_values("usage", ascending=False)

        cols = len(pitches)
        if fig is None:
            fig = plt.figure(figsize=(max(0.8 * height, 0.8 * cols + 1), height), layout="constrained")
        ax, table = fig.subplots(2, 1, height_ratios=[4.2, 1.25])

        # Background: a disc with a ring every 6 inches
        line, ink = "#8fb0bd", "#5f7f8c"
        ax.add_patch(plt.Circle((0, 0), 26, color="#e3f1f5", zorder=0))
        for r in (6, 12, 18, 24):
            style = "-" if r % 12 == 0 else (0, (4, 3))
            ax.add_patch(plt.Circle((0, 0), r, fill=False, ec=line, lw=1, ls=style, zorder=1))
        ax.plot([-28, 28], [0, 0], color=line, lw=1.2, zorder=1)
        ax.plot([0, 0], [-28, 28], color=line, lw=1.2, zorder=1)
        for r in (12, 24):
            kwargs = dict(s=f'{r}"', color=ink, fontsize=9, zorder=2)
            ax.text(0.5, r - 0.5, ha="left", va="top", **kwargs)
            ax.text(0.5, -r + 0.5, ha="left", va="bottom", **kwargs)
            ax.text(r - 0.5, 0.4, ha="right", va="bottom", **kwargs)
            ax.text(-r + 0.5, 0.4, ha="left", va="bottom", **kwargs)

        # One circle per pitch type. Most used first, so small circles are drawn on top of big ones.
        for i, (code, p) in enumerate(pitches.iterrows()):
            name, color = PITCH_TYPES.get(code, (code, OTHER[1]))
            radius = 5.6 * np.sqrt(p["usage"]) if proportional else 2.3  # area follows usage
            ax.add_patch(plt.Circle((p["x"], p["y"]), radius, fc=color, ec="#444444", lw=0.8, alpha=0.85, zorder=3))
            ax.plot(p["x"], p["y"], "o", color="#333333", ms=3, zorder=4)

            table.text(i, 3, name, ha="center", va="center", fontsize=10)
            table.plot([i - 0.2, i + 0.2], [2.3, 2.3], color=color, lw=9, solid_capstyle="round")
            table.text(i, 1.4, f"{p['usage']:.0%}", ha="center", va="center", fontsize=11)
            table.text(i, 0.6, f"{p['mph']:.1f}", ha="center", va="center", fontsize=11)
            table.text(i, -0.2, f"({p['y']:.1f}, {p['x']:.1f})", ha="center", va="center", fontsize=9)
        table.text(-0.6, 1.4, "USAGE", ha="right", va="center", fontsize=10, color=ink)
        table.text(-0.6, 0.6, "MPH", ha="right", va="center", fontsize=10, color=ink)
        table.text(-0.6, -0.2, "IVB, HB", ha="right", va="center", fontsize=9, color=ink)

        arm = d["arm_angle"].astype(float).mean() if "arm_angle" in d else np.nan
        if not np.isnan(arm):
            # Arm angle bar: rounded at the center, narrowing to an open circle on the 18 inch ring.
            # 0 degrees is sidearm and 90 is straight over the top.
            angle = np.radians(arm if d["p_throws"].iloc[0] == "R" else 180 - arm)
            ahead = np.array([np.cos(angle), np.sin(angle)])
            side = np.array([-ahead[1], ahead[0]])
            turn = np.linspace(np.pi / 2, 3 * np.pi / 2, 30)
            base = 1.1 * (np.outer(np.cos(turn), ahead) + np.outer(np.sin(turn), side))
            tip = np.array([17.1 * ahead - 0.5 * side, 17.1 * ahead + 0.5 * side])
            ax.add_patch(plt.Polygon(np.vstack([base, tip]), fc="#444444", ec="none", alpha=0.75, zorder=3.5))
            ax.add_patch(plt.Circle(18 * ahead, 0.9, fill=False, ec="#444444", lw=2, zorder=3.5))

        height = d["release_pos_z"].astype(float).mean()
        corners = [
            (-28, "left", "RELEASE HEIGHT", "n/a" if np.isnan(height) else f"{height:.1f} ft"),
            (28, "right", "ARM ANGLE", "n/a" if np.isnan(arm) else f"{arm:.0f}°"),
        ]
        for x, side, label, value in corners:
            ax.text(x, -24.5, label, ha=side, va="center", fontsize=8, color=ink)
            ax.text(x, -26.8, value, ha=side, va="center", fontsize=12, fontweight="bold")

        first, last = int(d["game_year"].min()), int(d["game_year"].max())
        years = f"{first}" if first == last else f"{first}-{last}"
        ax.set_title(f"{d['player_name'].iloc[0]}{versus}\n{years} Movement Profile (Induced Break)", fontsize=13)
        ax.set_xlim(-28.5, 28.5)
        ax.set_ylim(-28.5, 28.5)
        ax.set_aspect("equal")
        ax.axis("off")
        table.set_xlim(-1.4, max(cols, 4) - 0.4)
        table.set_ylim(-0.7, 3.5)
        table.axis("off")
        return ax

    def _hand(self, batter_hand):
        hand = BATTER_HANDS.get(str(batter_hand).lower())
        if hand is None:
            raise ValueError('batter_hand must be "all", "lefty", "righty" or "both"')
        return hand

    def _facing(self, df, hand):
        """The pitches to one side of the plate, and the text to add to the title."""
        return (df, "") if hand == "all" else (df[df["stand"] == hand], f" vs {hand}HB")

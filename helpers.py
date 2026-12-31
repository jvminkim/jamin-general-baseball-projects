import os
import re
import unicodedata
import warnings
from difflib import get_close_matches

import pandas as pd
from sqlalchemy import create_engine, text

# Savant `description` values. A contact is any swing where the bat touches the ball.
CONTACT_DESCRIPTIONS = (
    "foul", "foul_tip", "foul_bunt", "bunt_foul_tip",
    "hit_into_play", "hit_into_play_no_out", "hit_into_play_score",
)
# A swing is a contact or a swinging strike (including blocked swinging strikes).
SWING_DESCRIPTIONS = CONTACT_DESCRIPTIONS + ("swinging_strike", "swinging_strike_blocked")


class helpers:
    """Local PostgreSQL database. Calling helpers() creates the engine."""

    def __init__(self, password=None, user="postgres", host="localhost", port=5432, db="postgres"):
        # Set the PGPASSWORD environment variable, or pass password="..."
        password = password or os.environ["PGPASSWORD"]
        self.engine = create_engine(f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}")

    def read_table(self, table, query=None):
        """Return a whole table as a DataFrame, or the result of `query` if one is given."""
        sql = query or f"SELECT * FROM {table}"
        return pd.read_sql(sql, self.engine)

    def read_statcast(self, start_date=2023, end_date=2026, game_type="R", is_contact=False, is_swing=False):
        """Return every column of statcast_15_26 for a date range, both ends included.

        start_date, end_date: a year (2023) or a full date ("2023-04-15").
            A start year means January 1 and an end year means December 31.
        game_type: "R" is regular season. Pass None for all game types.
        is_contact: True keeps only pitches where the bat made contact (foul or in play).
        is_swing: True keeps only swings (contact or swinging strike).
        """
        start, end = str(start_date), str(end_date)
        if len(start) == 4:
            start += "-01-01"
        if len(end) == 4:
            end += "-12-31"

        sql = "SELECT * FROM statcast_15_26 WHERE game_date BETWEEN :start AND :end"
        params = {"start": start, "end": end}
        if game_type is not None:
            sql += " AND game_type = :game_type"
            params["game_type"] = game_type
        # Filter values are constants defined above, so building the list into the SQL is safe.
        if is_swing:
            sql += " AND description IN (" + ", ".join(f"'{d}'" for d in SWING_DESCRIPTIONS) + ")"
        elif is_contact:
            sql += " AND description IN (" + ", ".join(f"'{d}'" for d in CONTACT_DESCRIPTIONS) + ")"
        return pd.read_sql(text(sql), self.engine, params=params)

    def flip_lefties(self, df):
        """Flip lefty HB"""
        df = df.copy()
        mask = df['p_throws'] == 'L'
        df.loc[mask, 'pfx_x'] = df.loc[mask, 'pfx_x'] * -1
        return df

    def filter_df(self, df, pitcher_name=None, batter_name=None):
        """Keep only the pitches from a pitcher, to a batter, or both if both are given.

        Names can be "First Last" or "Last, First". Case, accents, periods, middle initials and Jr./II are
        ignored. A numeric MLB id works in place of a name.
        Warns when a name matches more than one player id, and keeps the pitches for all of them.
        Batter names are not in Statcast, so they are looked up by id with pybaseball, which needs the
        internet the first time in each session.
        """
        keep = pd.Series(True, index=df.index)
        if pitcher_name is not None:
            names = df[["pitcher", "player_name"]].dropna().drop_duplicates()
            names = names.set_axis(["id", "name"], axis=1)
            keep &= df["pitcher"].isin(self._find_ids(pitcher_name, names, df["pitcher"], "pitcher"))
        if batter_name is not None:
            names = None if self._is_id(batter_name) else self._batter_names(df)
            keep &= df["batter"].isin(self._find_ids(batter_name, names, df["batter"], "batter"))
        return df[keep].copy()

    def _find_ids(self, name, names, ids, role):
        """Player ids in the data that match a name, with a warning if there is more than one."""
        if self._is_id(name):
            return [int(name)]
        keys = names["name"].map(self._name_key)
        key = self._name_key(name)
        found = names[keys == key].drop_duplicates("id")
        if found.empty:
            close = names["name"][keys.str.contains(key, regex=False)].tolist()[:5]
            close = close or names["name"][keys.isin(get_close_matches(key, keys.unique(), n=5))].tolist()
            hint = f" Did you mean: {'; '.join(close)}?" if close else ""
            raise ValueError(f"no {role} named {name!r} in this data.{hint}")
        if len(found) > 1:
            players = "; ".join(f"{r.name} = {int(r.id)} ({(ids == r.id).sum():,} pitches)"
                                for r in found.itertuples(index=False, name="Player"))
            warnings.warn(
                f"{name!r} matches {len(found)} {role}s: {players}. Keeping all of them. "
                f"Pass the id instead of the name to pick one.", stacklevel=3,
            )
        return found["id"].tolist()

    def _batter_names(self, df):
        from pybaseball import playerid_reverse_lookup  # slow to import and only needed for batters

        ids = [int(i) for i in df["batter"].dropna().unique()]
        found = playerid_reverse_lookup(ids, key_type="mlbam")
        name = found["name_last"].str.title() + ", " + found["name_first"].str.title()
        return pd.DataFrame({"id": found["key_mlbam"], "name": name}).dropna()

    @staticmethod
    def _is_id(name):
        return not isinstance(name, str) or name.strip().isdigit()

    @staticmethod
    def _name_key(name):
        """Turn 'Castillo Jr., Luis F.' and 'luis castillo' into the same key, 'luiscastillo'."""
        name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().replace(".", "")
        if "," in name:
            last, first = name.split(",", 1)
            name = f"{first} {last}"
        name = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", name).strip()
        name = re.sub(r"^(\w{2,}) \w (?=\w)", r"\1 ", name)  # middle initial
        return re.sub(r"[^a-z]", "", name)

    def pitch_types(self, df):
        """Give definitions for pitch type"""

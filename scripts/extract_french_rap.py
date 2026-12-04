"""Extract only eligible rap rows into a private, temporary JSONL cache."""
import argparse, json, zipfile
import pandas as pd

def extract(archive, output):
    columns = ["id", "artist", "tag", "language", "lyrics"]
    count = 0
    with zipfile.ZipFile(archive) as source, source.open("song_lyrics.csv") as data, open(output, "w", encoding="utf-8") as target:
        for i, block in enumerate(pd.read_csv(data, usecols=columns, dtype=str, keep_default_na=False, chunksize=50000)):
            eligible = block["tag"].str.strip().str.casefold().eq("rap") & block["language"].str.strip().str.casefold().eq("fr") & block["lyrics"].str.strip().ne("")
            for song_id, artist, lyrics in block.loc[eligible, ["id", "artist", "lyrics"]].itertuples(index=False, name=None):
                target.write(json.dumps([song_id, artist, lyrics], ensure_ascii=False) + "\n")
                count += 1
            if (i+1) % 25 == 0:
                print(f"{50000*(i+1):,} source rows read; {count:,} eligible", flush=True)
    print(f"{count:,} eligible rows total", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    p.add_argument("temporary_output")
    args = p.parse_args()
    extract(args.archive, args.temporary_output)

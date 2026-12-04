"""Write an invented, redistributable French fixture with the Kaggle CSV columns."""
import argparse
import csv
import random
from pathlib import Path


def write_fixture(path: Path) -> None:
    rng = random.Random(1729)
    colors = "mauve or pâle rouge bleu vert rose blanc noir gris ocre indigo".split()
    objects = "lanterne roue craie plume table nacelle ardoise bille lettre loupe perle voile".split()
    places = ["au jardin", "sur le quai", "dans la serre", "près du pont", "sous la verrière",
              "à la gare", "sur le mur", "près du canal", "dans la cour", "à l'abri"]
    verbs = "glisse tourne danse passe roule brille oscille flotte penche monte".split()
    fields = "title tag artist year views features lyrics id language_cld3 language_ft language".split()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i in range(72):
            lines = [f"La {rng.choice(objects)} {rng.choice(colors)} {rng.choice(verbs)} {rng.choice(places)}."
                     for _ in range(8)]
            song = dict(title=f"Invented study fixture {i}", tag="rap",
                        artist="Jul" if i < 36 else f"Fixture artist {i % 5}", year=2020,
                        views=1, features="{}", lyrics="\n".join(lines[:4]) + "\n\n" + "\n".join(lines[4:]),
                        id=str(i + 1), language_cld3="fr", language_ft="fr", language="fr")
            writer.writerow(song)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/smoke/fixture.csv"))
    write_fixture(parser.parse_args().out)

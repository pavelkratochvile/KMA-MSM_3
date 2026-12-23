import csv
from pathlib import Path


class WineQualitySet:
    def __init__(self, filename: str, wine_type: str = "red"):
        self.filename = filename
        self.wine_type = wine_type

        self.fixed_acidity = []
        self.volatile_acidity = []
        self.citric_acid = []
        self.residual_sugar = []
        self.chlorides = []
        self.free_sulfur_dioxide = []
        self.total_sulfur_dioxide = []
        self.density = []
        self.ph = []
        self.sulphates = []
        self.alcohol = []
        self.quality = []

        path = Path(filename)
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter=";")
            next(reader, None)  # přeskočí hlavičku
            for cols in reader:
                if not cols:
                    continue
                self.fixed_acidity.append(float(cols[0]))
                self.volatile_acidity.append(float(cols[1]))
                self.citric_acid.append(float(cols[2]))
                self.residual_sugar.append(float(cols[3]))
                self.chlorides.append(float(cols[4]))
                self.free_sulfur_dioxide.append(float(cols[5]))
                self.total_sulfur_dioxide.append(float(cols[6]))
                self.density.append(float(cols[7]))
                self.ph.append(float(cols[8]))
                self.sulphates.append(float(cols[9]))
                self.alcohol.append(float(cols[10]))
                self.quality.append(int(float(cols[11])))

    def __len__(self):
        return len(self.quality)

if __name__ == "__main__":
    ws = WineQualitySet("winequality-red.csv")
    print(ws.alcohol)
import csv
from pathlib import Path
from scipy.stats import kendalltau, pearsonr, spearmanr
import math
from scipy.stats import norm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_predict
from sklearn.linear_model import LassoCV, lasso_path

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


def fisher_ci(r, n, hladina=0.95):
    z = math.atanh(r) 
    se = 1 / math.sqrt(n - 3)        
    z_krit = norm.ppf((1 + hladina) / 2)   

    dolni = math.tanh(z - z_krit * se) 
    horni = math.tanh(z + z_krit * se)
    return dolni, horni


def header(text):
    print()
    print(106 * "-")
    print(text)
    print(106 * "-")
    print()

if __name__ == "__main__":
    ws = WineQualitySet("winequality-red.csv")

    header("Pro všechny dvojice proměnných spočtěte Pearsonův, Spearmanův a Kendallův korelační koeficient.")

    # Nespojitá 'quality' nahrazena spojitou 'pH' (všechny proměnné jsou nyní spojité).
    promenne = [
        ("alcohol", ws.alcohol),
        ("density", ws.density),
        ("pH", ws.ph),
        ("volatile_acidity", ws.volatile_acidity),
        ("sulphates", ws.sulphates),
    ]

    print(f"{'Dvojice':<36} {'Pearson r (p)':<22} {'Spearman rho (p)':<24} {'Kendall tau (p)':<22}")
    print("-" * 106)

    for i in range(len(promenne)):
        for j in range(i + 1, len(promenne)):
            n1, x = promenne[i]
            n2, y = promenne[j]

            r, p_r = pearsonr(x, y)
            rho, p_rho = spearmanr(x, y)
            tau, p_tau = kendalltau(x, y)

            dvojice = f"{n1} - {n2}"
            p_txt = f"{r:+.4f} ({p_r:.2e})"
            s_txt = f"{rho:+.4f} ({p_rho:.2e})"
            k_txt = f"{tau:+.4f} ({p_tau:.2e})"

            print(f"{dvojice:<36} {p_txt:<22} {s_txt:<24} {k_txt:<22}")

    header("Otestujte jejich významnost a pro vybrané dvojice zkonstruujte intervaly spolehlivosti (např. pomocí Fisherovy z-transformace).")

    n = len(ws)

    for i in range(len(promenne)):
        for j in range(i + 1, len(promenne)):
            n1, x = promenne[i]
            n2, y = promenne[j]

            r, p_r = pearsonr(x, y)
            ci_low, ci_high = fisher_ci(r, n, 0.95)
            vyznamny = "ANO" if p_r < 0.05 else "NE"

            print(f"{n1} - {n2}: r = {r:+.4f}, p = {p_r:.2e}, vyznamny = {vyznamny}, 95% IS = [{ci_low:+.4f}, {ci_high:+.4f}]")

    # Pearson (r) - lineární závislost:
    # Ptá se, jak dobře body leží kolem přímky. Kdyby se vztah ohnul do oblouku
    # (např. do "U" nebo křivky, která nejdřív roste a pak brzdí), Pearson ho podcení.
    #
    # Spearman (rho) - monotónní závislost (přes pořadí):
    # Nejdřív převede obě proměnné na pořadí (1., 2., 3. ...) a pak spočítá Pearsona
    # z pořadí. Zajímá ho, zda když roste X, má Y tendenci pořád stejným směrem růst
    # (nebo klesat) - i když ne po přímce.
    #
    # Kendall (tau) - monotónní závislost (přes dvojice):
    # Porovnává všechny dvojice pozorování a počítá rozdíl mezi souhlasnými (oba směry
    # stejné) a nesouhlasnými (opačné) páry. Má stejnou filozofii jako Spearman, jen na
    # jiné škále - proto bývá co do absolutní hodnoty menší.

    nazvy = [n for n, _ in promenne]
    data = [np.array(x) for _, x in promenne]
    k = len(promenne)

    def korelacni_matice(metoda="pearson"):
        mat = np.eye(k)
        for i in range(k):
            for j in range(i + 1, k):
                if metoda == "pearson":
                    val, _ = pearsonr(data[i], data[j])
                elif metoda == "spearman":
                    val, _ = spearmanr(data[i], data[j])
                elif metoda == "kendall":
                    val, _ = kendalltau(data[i], data[j])
                else:
                    raise ValueError("Neznámá metoda")
                mat[i, j] = mat[j, i] = val
        return mat

    metoda = "pearson"
    mat = korelacni_matice(metoda)


    # 2. Matice bodových grafů (včetně bodového grafu proměnné proti sobě na diagonále)
    fig, axes = plt.subplots(k, k, figsize=(11, 11))

    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            ax.scatter(data[j], data[i], s=8, alpha=0.35, color="#2b5c8f")

            if i == k - 1:
                ax.set_xlabel(nazvy[j], fontsize=9)
            else:
                ax.set_xticks([])

            if j == 0:
                ax.set_ylabel(nazvy[i], fontsize=9)
            else:
                ax.set_yticks([])

    fig.suptitle("Matice bodových grafů (winequality-red.csv)", y=0.99)
    plt.tight_layout()
    plt.savefig("matice_bodovych_grafu.png", dpi=150)
    plt.show()


    cols_pg = ["alcohol", "density", "ph", "volatile_acidity", "sulphates"]
    df_pg = pd.DataFrame(
        {
            "alcohol": ws.alcohol,
            "density": ws.density,
            "ph": ws.ph,
            "volatile_acidity": ws.volatile_acidity,
            "sulphates": ws.sulphates,
        }
    )

    k = len(cols_pg)
    mat_pair = korelacni_matice("pearson")
    mat_part = np.eye(k)

    for i in range(k):
        for j in range(i + 1, k):
            x, y = cols_pg[i], cols_pg[j]
            covars_ij = [c for c in cols_pg if c not in (x, y)]
            res_ij = pg.partial_corr(data=df_pg, x=x, y=y, covar=covars_ij, method="pearson")
            r_ij = float(res_ij["r"].iloc[0])
            mat_part[i, j] = mat_part[j, i] = r_ij

    # Dvě heatmapy vedle sebe (párové vs. parciální korelace)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    titles = [
        "Párové korelace (Pearson r)",
        "Parciální korelace (Pearson r_par)",
    ]
    matrices = [mat_pair, mat_part]

    im = None
    for ax, mat_cur, title in zip(axes, matrices, titles):
        im = ax.imshow(mat_cur, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels(nazvy, rotation=30, ha="right")
        ax.set_yticklabels(nazvy)
        ax.set_title(title)

        for i in range(k):
            for j in range(k):
                ax.text(
                    j,
                    i,
                    f"{mat_cur[i, j]:+.2f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=9,
                )

    fig.subplots_adjust(right=0.88, wspace=0.18)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.025, 0.70])
    fig.colorbar(im, cax=cbar_ax, label="Korelační koeficient")
    fig.suptitle("Porovnání párových a parciálních korelací (winequality-red.csv)", y=0.98)
    plt.savefig("heatmapy_parove_vs_parcialni.png", dpi=150, bbox_inches="tight")
    plt.show()



    df_reg = pd.DataFrame(
        {
            "alcohol": ws.alcohol,
            "density": ws.density,
            "ph": ws.ph,
            "volatile_acidity": ws.volatile_acidity,
            "sulphates": ws.sulphates,
        }
    )

    predictors = ["alcohol", "ph", "volatile_acidity", "sulphates"]
    y = df_reg["density"]
    X = sm.add_constant(df_reg[predictors])

    # 1. Lineární regresní model (OLS)
    model = sm.OLS(y, X).fit()

    # 2. Odhady parametrů, 95% CI, testy významnosti, R^2 a adjustovaný R^2
    ci = model.conf_int()
    params_table = pd.DataFrame(
        {
            "coef": model.params,
            "std_err": model.bse,
            "ci_low_95": ci[0],
            "ci_high_95": ci[1],
            "t_stat": model.tvalues,
            "p_val": model.pvalues,
        }
    )

    header("Vícerozměrný regresní model")

    print(params_table.to_string())
    print(f"R^2: {model.rsquared:.4f}")
    print(f"Adjusted R^2: {model.rsquared_adj:.4f}")

    # 3. Ověření předpokladů modelu
    resid = model.resid
    fitted = model.fittedvalues

    jb_stat, jb_p, _, _ = jarque_bera(resid)
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, model.model.exog)
    reset_res = linear_reset(model, power=2, use_f=True)

    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    leverage = influence.hat_matrix_diag
    n = len(y)
    p = X.shape[1]
    cook_thresh = 4 / n
    lev_thresh = 2 * p / n

    print(f"Normalita (Jarque-Bera): stat={jb_stat:.4f}, p={jb_p:.4e}")
    print(f"Homoskedasticita (Breusch-Pagan): LM={bp_lm:.4f}, p={bp_p:.4e}")
    print(f"Linearita (Ramsey RESET, power=2): F={reset_res.fvalue:.4f}, p={reset_res.pvalue:.4e}")
    print(f"Vlivná pozorování - Cook's D > 4/n ({cook_thresh:.5f}): {int((cooks_d > cook_thresh).sum())}")
    print(f"Vlivná pozorování - leverage > 2p/n ({lev_thresh:.5f}): {int((leverage > lev_thresh).sum())}")

    # 4. Vizualizace
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    # Rezidua vs. vyrovnané hodnoty (linearita)
    axes[0, 0].scatter(fitted, resid, alpha=0.35, s=12)
    axes[0, 0].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0, 0].set_title("Rezidua vs. vyrovnané hodnoty")
    axes[0, 0].set_xlabel("Vyrovnané hodnoty (density)")
    axes[0, 0].set_ylabel("Rezidua")

    # Q-Q graf reziduí (normalita)
    sm.qqplot(resid, line="45", fit=True ,ax=axes[0, 1], marker="o", markersize=2.5, alpha=0.4)
    axes[0, 1].set_title("Q-Q graf reziduí")

    # Cookova vzdálenost
    axes[1, 0].stem(np.arange(n), cooks_d, markerfmt=",", basefmt=" ")
    axes[1, 0].axhline(cook_thresh, color="red", linestyle="--", linewidth=1, label=f"4/n = {cook_thresh:.5f}")
    axes[1, 0].set_title("Cookova vzdálenost")
    axes[1, 0].set_xlabel("Index pozorování")
    axes[1, 0].set_ylabel("Cook's D")
    axes[1, 0].legend()

    # Leverage vs. studentizovaná rezidua
    stud_resid = influence.resid_studentized_internal
    axes[1, 1].scatter(leverage, stud_resid, alpha=0.35, s=12)
    axes[1, 1].axvline(lev_thresh, color="red", linestyle="--", linewidth=1, label=f"2p/n = {lev_thresh:.5f}")
    axes[1, 1].axhline(0, color="gray", linestyle=":", linewidth=1)
    axes[1, 1].set_title("Leverage vs. studentizovaná rezidua")
    axes[1, 1].set_xlabel("Leverage")
    axes[1, 1].set_ylabel("Studentizovaná rezidua")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("regrese_density_diagnostika.png", dpi=150, bbox_inches="tight")
    plt.show()


    header("Multikolinearita")
    
    predictors = ["alcohol", "ph", "volatile_acidity", "sulphates"]
    X_raw = df_reg[predictors].copy()

    # 1. Korelační matice samotných regresorů (bez cílové proměnné density)
    corr_X = X_raw.corr(method="pearson")
    print("Korelační matice regresorů (Pearson):")
    print(corr_X.round(4).to_string())

    # 2. VIF pro každý regresor (s konstantou pro správné R_j^2)
    X_const = sm.add_constant(X_raw)
    vif_df = pd.DataFrame(
        {
            "promenna": predictors,
            "VIF": [
                variance_inflation_factor(X_const.values, i + 1)  # +1 kvůli 'const' na indexu 0
                for i in range(len(predictors))
            ],
        }
    )
    vif_df["R2_ostatni"] = 1.0 - (1.0 / vif_df["VIF"])
    print("\nVIF a podíl vysvětleného rozptylu ostatními regresory:")
    print(vif_df.to_string(index=False))

    # 3. Číslo podmíněnosti (Condition Number)
    # U standardizovaných regresorů (bez konstanty) vidíte čistě závislost mezi prediktory;
    # statsmodels v summary() počítá cond. no. ze škálované návrhové matice včetně konstanty.
    X_std = (X_raw - X_raw.mean()) / X_raw.std(ddof=0)
    cond_num_std = np.linalg.cond(X_std.values)

    # Pro srovnání i přímo z matice modelu (stejný princip jako v summary)
    design_scaled = np.column_stack(
        [np.ones(len(X_raw)), X_std.values]
    )
    cond_num_model = np.linalg.cond(design_scaled)

    print(f"\nČíslo podmíněnosti (standardizované regresory): {cond_num_std:.2f}")
    print(f"Číslo podmíněnosti (s konstantou, škálováno):  {cond_num_model:.2f}")

    header("Výběr proměnných a srovnání modelů.")

    predictors = ["alcohol", "ph", "volatile_acidity", "sulphates"]
    target = "density"

    data = df_reg[predictors + [target]].dropna().copy()
    y = data[target]


    # =========================================================
    # 1. KROKOVÁ REGRESE (obousměrná stepwise podle AIC / BIC)
    # =========================================================
    def stepwise_ols(df, target_col, candidate_cols, criterion="aic"):
        included = []
        best_score = np.inf

        while True:
            changed = False

            # Krok A: zkusit přidat nejlepší zbývající proměnnou
            excluded = [c for c in candidate_cols if c not in included]
            candidate_scores_add = []
            for col in excluded:
                X = sm.add_constant(df[included + [col]])
                fit = sm.OLS(df[target_col], X).fit()
                score = fit.aic if criterion == "aic" else fit.bic
                candidate_scores_add.append((score, col))

            if candidate_scores_add:
                candidate_scores_add.sort(key=lambda t: t[0])
                best_add_score, best_add_col = candidate_scores_add[0]
                if best_add_score < best_score - 1e-9:
                    included.append(best_add_col)
                    best_score = best_add_score
                    changed = True

            # Krok B: zkusit odebrat nejhorší zařazenou proměnnou
            if len(included) > 1:
                candidate_scores_drop = []
                for col in included:
                    trial = [c for c in included if c != col]
                    X = sm.add_constant(df[trial])
                    fit = sm.OLS(df[target_col], X).fit()
                    score = fit.aic if criterion == "aic" else fit.bic
                    candidate_scores_drop.append((score, col))

                candidate_scores_drop.sort(key=lambda t: t[0])
                best_drop_score, best_drop_col = candidate_scores_drop[0]
                if best_drop_score < best_score - 1e-9:
                    included.remove(best_drop_col)
                    best_score = best_drop_score
                    changed = True

            if not changed:
                break

        X_final = sm.add_constant(df[included]) if included else sm.add_constant(pd.DataFrame(index=df.index))
        final_model = sm.OLS(df[target_col], X_final).fit()
        return included, best_score, final_model


    for crit in ("aic", "bic"):
        cols_sel, score_sel, model_sel = stepwise_ols(data, target, predictors, criterion=crit)
        print(f"Stepwise ({crit.upper()}): vybráno = {cols_sel} | {crit.upper()} = {score_sel:.2f} | R2 = {model_sel.rsquared:.4f}")


    # =========================================================
    # 2. PENALIZOVANÁ REGRESE S KŘÍŽOVOU VALIDACÍ (RidgeCV, LassoCV)
    # =========================================================
    X = data[predictors]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    alphas = np.logspace(-6, 1, 100)

    # Ridge s CV
    ridge_pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas, cv=cv))
    ridge_pipe.fit(X, y)
    ridge_model = ridge_pipe.named_steps["ridgecv"]

    ridge_coefs = pd.Series(ridge_model.coef_, index=predictors)
    print(f"\nRidgeCV: nejlepší alpha = {ridge_model.alpha_:.6g} | R2 (train) = {ridge_pipe.score(X, y):.4f}")
    print("Ridge koeficienty (na standardizovaných X):")
    print(ridge_coefs.round(6).to_string())

    # Lasso s CV
    lasso_pipe = make_pipeline(StandardScaler(), LassoCV(cv=cv, random_state=42, max_iter=10000))
    lasso_pipe.fit(X, y)
    lasso_model = lasso_pipe.named_steps["lassocv"]

    lasso_coefs = pd.Series(lasso_model.coef_, index=predictors)
    selected_lasso = lasso_coefs[lasso_coefs != 0].index.tolist()
    print(f"\nLassoCV: nejlepší alpha = {lasso_model.alpha_:.6g} | R2 (train) = {lasso_pipe.score(X, y):.4f}")
    print(f"Lasso vybrané proměnné (nenulové): {selected_lasso}")
    print("Lasso koeficienty (na standardizovaných X):")
    print(lasso_coefs.round(6).to_string())

    header("Porovnání výsledných modelů.")
    
    y_arr = y.to_numpy(dtype=float)
    n = len(y_arr)
    p_all = len(predictors)

    def rmse(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

    def eval_ols_row(cols, label):
        X_ols = sm.add_constant(data[cols])
        fit = sm.OLS(y_arr, X_ols).fit()
        oof = np.zeros_like(y_arr, dtype=float)
        for tr_idx, te_idx in cv.split(X_ols):
            m = sm.OLS(y_arr[tr_idx], X_ols.iloc[tr_idx]).fit()
            oof[te_idx] = m.predict(X_ols.iloc[te_idx])
        return {
            "model": label,
            "k_pred": len(cols),
            "adj_r2": fit.rsquared_adj,
            "aic": fit.aic,
            "bic": fit.bic,
            "cv_rmse": rmse(y_arr, oof),
        }

    # Vezme výsledek posledního běhu stepwise_ols (případně tam dejte natvrdo ["alcohol", "ph", "sulphates"])
    step_cols = cols_sel if cols_sel else ["alcohol", "ph", "sulphates"]

    ridge_oof = cross_val_predict(ridge_pipe, X, y_arr, cv=cv)
    ridge_r2 = ridge_pipe.score(X, y)
    ridge_adj_r2 = 1.0 - (1.0 - ridge_r2) * (n - 1) / (n - p_all - 1)

    lasso_oof = cross_val_predict(lasso_pipe, X, y_arr, cv=cv)
    lasso_r2 = lasso_pipe.score(X, y)
    k_nz = int(np.sum(lasso_model.coef_ != 0))
    lasso_adj_r2 = 1.0 - (1.0 - lasso_r2) * (n - 1) / (n - k_nz - 1)

    comp_df = pd.DataFrame([
        eval_ols_row(predictors, "Full OLS"),
        eval_ols_row(step_cols, f"Stepwise ({crit.upper()})"),
        {
            "model": f"RidgeCV (alpha={ridge_model.alpha_:.3g})",
            "k_pred": p_all,
            "adj_r2": ridge_adj_r2,
            "aic": np.nan,
            "bic": np.nan,
            "cv_rmse": rmse(y_arr, ridge_oof),
        },
        {
            "model": f"LassoCV (alpha={lasso_model.alpha_:.3g})",
            "k_pred": k_nz,
            "adj_r2": lasso_adj_r2,
            "aic": np.nan,
            "bic": np.nan,
            "cv_rmse": rmse(y_arr, lasso_oof),
        },
    ])
    print("\nPorovnání modelů:")
    print(comp_df.to_string(index=False))



    X = data[predictors].to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # Standardizace pro regularizační cestu
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 1. LassoCV (máme i mse_path_ pro graf CV chyby)
    alphas_grid = np.logspace(-7, -2, 100)
    lasso_cv = LassoCV(alphas=alphas_grid, cv=cv, random_state=42, max_iter=10000)
    lasso_cv.fit(X_scaled, y_arr)

    # Out-of-fold predikce pro graf predikovaných vs. skutečných hodnot
    lasso_pipe = make_pipeline(
        StandardScaler(),
        LassoCV(alphas=alphas_grid, cv=cv, random_state=42, max_iter=10000),
    )
    y_pred_cv = cross_val_predict(lasso_pipe, data[predictors], y_arr, cv=cv)

    # 2. Výpočet regularizační cesty
    alphas_path, coefs_path, _ = lasso_path(X_scaled, y_arr, alphas=alphas_grid, max_iter=10000)

    # =========================================================
    # VYKRESLENÍ VŠECH 3 GRAFŮ DO JEDNOHO OBRÁZKU (1x3)
    # =========================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Graf A: Regularizační cesta koeficientů Lasso
    for i, name in enumerate(predictors):
        axes[0].plot(alphas_path, coefs_path[i], linewidth=2, label=name)
    axes[0].axvline(
        lasso_cv.alpha_, color="black", linestyle="--", linewidth=1.2,
        label=f"opt. alpha = {lasso_cv.alpha_:.2e}"
    )
    axes[0].set_xscale("log")
    axes[0].axhline(0, color="gray", linestyle=":", linewidth=1)
    axes[0].set_title("Regularizační cesta Lasso")
    axes[0].set_xlabel(r"$\alpha$ (log měřítko)")
    axes[0].set_ylabel("Standardizovaný koeficient")
    axes[0].legend(fontsize=8, loc="best")
    axes[0].grid(alpha=0.25)

    # Graf B: Závislost CV RMSE na parametru alpha
    cv_rmse_mean = np.sqrt(lasso_cv.mse_path_.mean(axis=1))
    cv_rmse_std = np.sqrt(lasso_cv.mse_path_).std(axis=1)
    axes[1].plot(lasso_cv.alphas_, cv_rmse_mean, color="#2b6cb0", linewidth=2, label="Průměrné CV RMSE")
    axes[1].fill_between(
        lasso_cv.alphas_,
        cv_rmse_mean - cv_rmse_std,
        cv_rmse_mean + cv_rmse_std,
        color="#2b6cb0", alpha=0.15, label="± 1 SD (napříč foldy)"
    )
    axes[1].axvline(
        lasso_cv.alpha_, color="#c53030", linestyle="--", linewidth=1.2,
        label=f"opt. alpha = {lasso_cv.alpha_:.2e}"
    )
    axes[1].set_xscale("log")
    axes[1].set_title("Chyba CV v závislosti na penalizaci")
    axes[1].set_xlabel(r"$\alpha$ (log měřítko)")
    axes[1].set_ylabel("CV RMSE (density)")
    axes[1].legend(fontsize=8, loc="best")
    axes[1].grid(alpha=0.25)

    # Graf C: Predikované vs. skutečné hodnoty
    axes[2].scatter(y_arr, y_pred_cv, alpha=0.35, s=14, color="#2f855a")
    lims = [min(y_arr.min(), y_pred_cv.min()), max(y_arr.max(), y_pred_cv.max())]
    axes[2].plot(lims, lims, color="#c53030", linestyle="--", linewidth=1.5, label="Ideál (y = x)")
    rmse_val = np.sqrt(mean_squared_error(y_arr, y_pred_cv))
    axes[2].set_title(f"Predikované vs. skutečné (CV RMSE = {rmse_val:.5f})")
    axes[2].set_xlabel("Skutečná density")
    axes[2].set_ylabel("Predikovaná density (CV)")
    axes[2].legend(fontsize=8, loc="best")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("lasso_vizualizace_3grafy.png", dpi=150, bbox_inches="tight")
    plt.show()

    print()
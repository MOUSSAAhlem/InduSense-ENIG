from pathlib import Path
import numpy as np
import pandas as pd


def calculer_puissance_cubique(vitesse_tr_min, vitesse_nom, puissance_nom):
    """Loi d'affinite simplifiee pour charge centrifuge (P proportionnelle a N^3)."""
    return puissance_nom * (vitesse_tr_min / vitesse_nom) ** 3


def calculer_courant_triphase(puissance_kw, tension_v, cos_phi):
    """Courant de ligne efficace en regime triphase equilibre."""
    return (puissance_kw * 1000.0) / (np.sqrt(3.0) * tension_v * cos_phi)


def simuler_temperature(temps, pertes_kw, t_amb=25.0, r_th=4.0, tau=120.0):
    """Schema d'Euler explicite pour le modele thermique du premier ordre."""
    temp = np.zeros_like(temps, dtype=float)
    temp[0] = t_amb + 20.0
    for k in range(1, len(temps)):
        dt = temps[k] - temps[k - 1]
        derivee = (-(temp[k - 1] - t_amb) + r_th * pertes_kw[k - 1]) / tau
        temp[k] = temp[k - 1] + derivee * dt
    return temp


def generer_csv_nominal(fichier_sortie="scenario_nominal.csv", duree_s=600.0, dt=1.0, seed=42):
    rng = np.random.default_rng(seed)
    temps = np.arange(0.0, duree_s, dt)
    n_points = len(temps)

    
    n_nom = 1450.0
    u_nom = 400.0
    p_nom = 7.5
    cos_phi_nom = 0.85

    vitesse = n_nom + rng.normal(0.0, 2.0, n_points)
    tension = u_nom + rng.normal(0.0, 2.0, n_points)
    cos_phi = np.clip(cos_phi_nom + rng.normal(0.0, 0.01, n_points), 0.1, 1.0)

    puissance = np.maximum(calculer_puissance_cubique(vitesse, n_nom, p_nom) + rng.normal(0.0, 0.05, n_points), 0.0)
    courant = np.maximum(calculer_courant_triphase(puissance, tension, cos_phi) + rng.normal(0.0, 0.05, n_points), 0.0)

    pertes_kw = 0.85 + 0.05 * (puissance / p_nom)
    temperature = simuler_temperature(temps, pertes_kw) + rng.normal(0.0, 0.15, n_points)

    df = pd.DataFrame({
        "temps": np.round(temps, 2),
        "N": np.round(vitesse, 2),
        "U": np.round(tension, 2),
        "I": np.round(courant, 3),
        "P": np.round(puissance, 3),
        "cos_phi": np.round(cos_phi, 3),
        "T": np.round(temperature, 2),
    })

    chemin = Path(__file__).resolve().parent / fichier_sortie
    df.to_csv(chemin, index=False)
    return chemin


if __name__ == "__main__":
    csv_genere = generer_csv_nominal()
    print(f"Fichier CSV genere : {csv_genere}")
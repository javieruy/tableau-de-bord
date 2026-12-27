"""Votre tableau de bord. Vous n'avez rien à modifier ici : vos réglages sont dans reglages.py."""
import io
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import is_color_like, to_rgb
from mplsoccer import Pitch, PyPizza

from reglages import COULEUR_1, COULEUR_2, EQUIPE, TITRE

DOSSIER = pathlib.Path(__file__).parent / "donnees"
st.set_page_config(page_title=TITRE)


# ---------- 1. Les données ----------
@st.cache_data
def lire(nom):
    return pd.read_csv(DOSSIER / nom)


matchs, joueurs = lire("matchs.csv"), lire("joueurs.csv")
tirs = lire("tirs.csv").assign(xg=lambda t: t["xg_cours"])


# ---------- 2. Les dessins : les mêmes que dans vos notebooks ----------
SOURCE = ("Ligue 1, saison 2017-2018.\n"
          "Données : Pappalardo et al. (2019), Wyscout, CC BY 4.0, modifiées.")

def carte_des_tirs(match_id, couleur_but="#FF7A2F", tirs_a_montrer=None):
    """Dessine les tirs des deux équipes : chacune attaque de son côté."""
    match = matchs[matchs["match_id"] == match_id].iloc[0]
    if tirs_a_montrer is None:
        tirs_a_montrer = tirs
    choix = tirs_a_montrer[tirs_a_montrer["match_id"] == match_id]

    terrain = Pitch(pitch_type="wyscout", pitch_color="#1B7A45", line_color="white")
    fig, ax = terrain.draw(figsize=(10, 8.4))
    fig.set_facecolor("#F4F8F1")
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.125, top=0.895)

    for equipe, cote in [(match["domicile"], "gauche"), (match["exterieur"], "droite")]:
        t = choix[choix["equipe"] == equipe]
        # Dans le fichier, tout le monde attaque vers la droite.
        # On retourne donc l'équipe à domicile pour la placer à gauche.
        x = 100 - t["x"] if cote == "gauche" else t["x"]
        y = 100 - t["y"] if cote == "gauche" else t["y"]
        but = t["but"] == 1
        # La taille est fixe ; dans le notebook 6, elle dépendra du danger (xG).
        taille = 260 if "xg" not in t else 60 + 1100 * t["xg"]
        gros = taille[but] if "xg" in t else taille
        petit = taille[~but] if "xg" in t else taille
        ax.scatter(x[~but], y[~but], s=petit, color="none", edgecolor="white", linewidth=2.5)
        ax.scatter(x[but], y[but], s=gros, color=couleur_but, edgecolor="white", linewidth=2.5, zorder=3)
        legende = f"{equipe} · {len(t)} tir{'s' if len(t) > 1 else ''}"
        if "xg" in t:
            legende += f" · {t['xg'].sum():.1f} xG".replace(".", ",")
        fig.text(0.27 if cote == "gauche" else 0.73, 0.908, legende,
                 ha="center", va="center", size=17, weight="bold", color="#0B3B2A")

    jour = pd.to_datetime(match["date"]).strftime("%d/%m/%Y")
    fig.text(0.5, 0.963, f"{match['domicile']} {match['buts_dom']} - {match['buts_ext']} {match['exterieur']}",
             ha="center", va="center", size=25, weight="bold", color="#0B3B2A")
    ax.scatter([], [], s=200, color=couleur_but, edgecolor="#0B3B2A", linewidth=2, label="But")
    ax.scatter([], [], s=200, color="white", edgecolor="#0B3B2A", linewidth=2, label="Tir sans but")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.05),
               ncol=2, fontsize=15, frameon=False, labelcolor="#0B3B2A")
    fig.text(0.5, 0.028, f"Journée {match['journee']}, {jour}. {SOURCE}",
             ha="center", va="center", size=12, color="#0B3B2A")
    return fig

def contre_son_camp(match_id):
    """Combien de buts du score ne viennent pas d'un tir de l'équipe ?"""
    match = matchs[matchs["match_id"] == match_id].iloc[0]
    buts_tires = tirs[tirs["match_id"] == match_id]["but"].sum()
    return int(match["buts_dom"] + match["buts_ext"] - buts_tires)


def courbe_xg(match_id, tirs_xg, couleurs):
    """Le total de xG de chaque équipe, minute après minute."""
    match = matchs[matchs["match_id"] == match_id].iloc[0]
    t = tirs_xg[tirs_xg["match_id"] == match_id].sort_values(["mi_temps", "minute"])
    fin = max(95, t["minute"].max())
    fig, ax = plt.subplots(figsize=(9, 5))
    for equipe, couleur in [(match["domicile"], couleurs[0]), (match["exterieur"], couleurs[1])]:
        e = t[t["equipe"] == equipe]
        x = [0, *e["minute"], fin]
        y = [0, *e["xg"].cumsum(), e["xg"].sum()]
        ax.step(x, y, where="post", color=couleur, linewidth=3, label=equipe)
        b = e["xg"].cumsum()[e["but"] == 1]
        ax.scatter(e["minute"][e["but"] == 1], b, s=110, color=couleur,
                   edgecolor="#0B3B2A", linewidth=1.5, zorder=3)
    ax.set_xlabel("Minute")
    ax.set_ylabel("xG cumulés")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"{match['domicile']} {match['buts_dom']} - {match['buts_ext']} {match['exterieur']}")
    return fig


indicateurs = {"buts": "Buts", "xg": "xG", "tirs": "Tirs", "tirs_cadres": "Tirs\ncadrés",
               "passes_dec": "Passes\ndécisives", "passes_cles": "Passes\nclés",
               "centres": "Centres", "passes_reussies": "Passes\nréussies"}

def percentiles(poste, minutes_min=900):
    """Compare, par 90 minutes, les joueurs d'un même poste."""
    groupe = joueurs[(joueurs["poste"] == poste) & (joueurs["minutes"] >= minutes_min)]
    groupe = groupe.set_index("joueur_id")
    par_90 = groupe[list(indicateurs)].div(groupe["minutes"], axis=0) * 90
    rangs = (par_90.rank(pct=True) * 100).round().astype(int)
    return groupe[["joueur", "equipe", "minutes"]].join(rangs)


def radar(joueur_id, autre_id=None, couleur="#FF7A2F"):
    """Un joueur seul, ou deux joueurs du même poste."""
    poste = joueurs.loc[joueurs["joueur_id"] == joueur_id, "poste"].iloc[0]
    rangs = percentiles(poste)
    valeurs = rangs.loc[joueur_id, list(indicateurs)].tolist()
    cadre = dict(facecolor="white", edgecolor="#0B3B2A", boxstyle="round,pad=0.15")
    style = dict(figsize=(6, 6), param_location=125,
                 kwargs_params=dict(fontsize=15, va="center", color="#0B3B2A"),
                 kwargs_values=dict(fontsize=14, color="#0B3B2A", bbox=cadre))
    dessin = PyPizza(params=list(indicateurs.values()), background_color="#F4F8F1")
    if autre_id is None:
        fig, ax = dessin.make_pizza(valeurs, slice_colors=[couleur] * 4 + ["#8FC7A3"] * 4, **style)
        return fig
    # À deux, les nombres se chevauchent : on les lit dans le tableau, sous le radar.
    style["kwargs_values"] = dict(visible=False)
    autres = rangs.loc[autre_id, list(indicateurs)].tolist()
    fig, ax = dessin.make_pizza(valeurs, compare_values=autres, **style, kwargs_compare_values=dict(visible=False),
                                kwargs_slices=dict(facecolor=couleur, edgecolor="#0B3B2A"),
                                kwargs_compare=dict(facecolor="#8FC7A3", edgecolor="#0B3B2A"))
    for i, teinte in [(joueur_id, couleur), (autre_id, "#8FC7A3")]:
        ax.bar(0, 0, color=teinte, edgecolor="#0B3B2A", label=rangs.loc[i, "joueur"])
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=14, labelcolor="#0B3B2A", bbox_to_anchor=(0.5, -0.1))
    return fig


# ---------- 3. La feuille de votre club ----------
COLONNES = ["match", "minute", "equipe", "joueur", "action", "zone"]
EQUIPES_CLUB = {"mon club": "Mon club", "adversaire": "Adversaire"}
ACTIONS_CLUB = {"tir": "Tir", "but": "But", "recuperation": "Récupération", "perte": "Perte"}

def simple(valeur):
    """Récupération, recuperation et RÉCUPÉRATION deviennent le même mot."""
    return str(valeur).strip().lower().replace("é", "e")

def nom_du_match(valeur):
    """Une date ou un nombre devient un texte lisible."""
    if hasattr(valeur, "strftime"):
        return valeur.strftime("%d/%m/%Y")
    if isinstance(valeur, float) and valeur == int(valeur):
        return str(int(valeur))
    return str(valeur).strip()

def lire_feuille(fichier, nom=""):
    """Ouvre la feuille (.xlsx ou .csv), uniformise les mots, ajoute x et y."""
    if str(nom or fichier).lower().endswith(".csv"):
        octets = fichier.read() if hasattr(fichier, "read") else open(fichier, "rb").read()
        try:
            texte = octets.decode("utf-8-sig")
        except UnicodeDecodeError:
            texte = octets.decode("cp1252")          # les accents d'un Excel français
        titres = (texte.splitlines() or [""])[0]
        separateur = ";" if titres.count(";") > titres.count(",") else ","
        f = pd.read_csv(io.StringIO(texte), sep=separateur, skip_blank_lines=False)
    else:
        f = pd.read_excel(fichier)
    f.columns = [simple(c) for c in f.columns]
    absentes = [c for c in COLONNES if c not in f.columns]
    if absentes:
        raise ValueError("Colonnes absentes de la feuille : " + ", ".join(absentes))
    f = f[COLONNES].dropna(how="all").copy()
    f["match"] = f["match"].map(nom_du_match, na_action="ignore")
    f["minute"] = pd.to_numeric(f["minute"], errors="coerce")
    f["joueur"] = pd.to_numeric(f["joueur"], errors="coerce").round().astype("Int64")
    f["equipe"] = f["equipe"].map(lambda v: EQUIPES_CLUB.get(simple(v), v))
    f["action"] = f["action"].map(lambda v: ACTIONS_CLUB.get(simple(v), v))
    f["zone"] = f["zone"].astype(str).str.strip().str.upper()
    morceaux = f["zone"].str.extract(r"^([A-H])0?([1-9]|1[0-2])$")
    f["x"] = (morceaux[1].astype(float) - 0.5) * 100 / 12
    f["y"] = (morceaux[0].map("ABCDEFGH".index, na_action="ignore").astype(float) + 0.5) * 100 / 8
    return f

def controler(feuille):
    """Liste ce qui paraît faux, avec le numéro de ligne d'Excel."""
    soucis = []
    def noter(lignes, texte):
        soucis.extend((i + 2, texte) for i in feuille.index[lignes])
    nous = feuille["equipe"] == "Mon club"
    tir = feuille["action"].isin(["Tir", "But"])
    noter(feuille["match"].isna(), "match vide")
    noter(feuille["x"].isna(), "zone impossible")
    noter(~feuille["minute"].between(0, 130), "minute impossible")
    noter(~feuille["equipe"].isin(EQUIPES_CLUB.values()), "équipe inconnue")
    noter(~feuille["action"].isin(ACTIONS_CLUB.values()), "action inconnue")
    noter(nous & feuille["joueur"].isna(), "numéro du joueur absent")
    noter(tir & (feuille["x"] < 50), "tir depuis sa propre moitié : à vérifier")
    noter(feuille.duplicated(COLONNES), "même ligne écrite deux fois")
    return pd.DataFrame(soucis, columns=["ligne", "problème"]).sort_values("ligne", ignore_index=True)


def carte_du_club(feuille, match, mention="", couleur_but="#FF7A2F"):
    """Dessine les tirs des deux équipes, au centre de la zone notée."""
    t = feuille[(feuille["match"] == match) & feuille["action"].isin(["Tir", "But"])].dropna(subset=["x", "y"])
    # Plusieurs tirs dans la même zone : on les écarte un peu pour les voir tous.
    rang = t.groupby(["equipe", "zone"]).cumcount() % 7
    t = t.assign(x=t["x"] + rang.map([0, -2.4, 2.4, -2.4, 2.4, 0, 0].__getitem__),
                 y=t["y"] + rang.map([0, -3.6, 3.6, 3.6, -3.6, -5, 5].__getitem__))
    terrain = Pitch(pitch_type="wyscout", pitch_color="#1B7A45", line_color="white")
    fig, ax = terrain.draw(figsize=(10, 8.4))
    fig.set_facecolor("#F4F8F1")
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.125, top=0.895)
    score = {}
    for equipe, cote in [("Mon club", "gauche"), ("Adversaire", "droite")]:
        e = t[t["equipe"] == equipe]
        x = 100 - e["x"] if cote == "gauche" else e["x"]
        y = 100 - e["y"] if cote == "gauche" else e["y"]
        but = e["action"] == "But"
        ax.scatter(x[~but], y[~but], s=260, color="none", edgecolor="white", linewidth=2.5)
        ax.scatter(x[but], y[but], s=260, color=couleur_but, edgecolor="white", linewidth=2.5, zorder=3)
        score[equipe] = but.sum()
        fig.text(0.27 if cote == "gauche" else 0.73, 0.908, f"{equipe} · {len(e)} tir{'s' if len(e) > 1 else ''}",
                 ha="center", va="center", size=17, weight="bold", color="#0B3B2A")
    fig.text(0.5, 0.963, f"{match} : Mon club {score['Mon club']} - {score['Adversaire']} Adversaire",
             ha="center", va="center", size=23, weight="bold", color="#0B3B2A")
    ax.scatter([], [], s=200, color=couleur_but, edgecolor="#0B3B2A", linewidth=2, label="But")
    ax.scatter([], [], s=200, color="white", edgecolor="#0B3B2A", linewidth=2, label="Tir sans but")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.05),
               ncol=2, fontsize=15, frameon=False, labelcolor="#0B3B2A")
    pied = "Positions approchées : le centre de chaque zone."
    fig.text(0.5, 0.028, f"{mention}. {pied}" if mention else pied, ha="center", va="center", size=13, color="#0B3B2A")
    return fig

def bilan_du_club(feuille):
    """Une ligne par match, dans l'ordre de la feuille."""
    tir, nous = feuille["action"].isin(["Tir", "But"]), feuille["equipe"] == "Mon club"
    but, haut = feuille["action"] == "But", feuille["x"] > 50
    return pd.DataFrame({
        "Tirs": tir & nous, "Tirs reçus": tir & ~nous,
        "Buts": but & nous, "Buts reçus": but & ~nous,
        "Récupérations hautes": (feuille["action"] == "Récupération") & nous & haut,
        "Pertes": (feuille["action"] == "Perte") & nous,
    }).groupby(feuille["match"], sort=False).sum()

def evolution_du_club(feuille, mention="", couleurs=("#1B7A45", "#FF7A2F")):
    """Les tirs de votre club et ceux de l'adversaire, match après match."""
    b = bilan_du_club(feuille)
    fig, ax = plt.subplots(figsize=(9, 5))
    for colonne, couleur, nom in [("Tirs", couleurs[0], "Mon club"), ("Tirs reçus", couleurs[1], "Adversaire")]:
        ax.plot(b.index, b[colonne], color=couleur, linewidth=3, marker="o", markersize=11, label=nom)
        for i, v in enumerate(b[colonne]):
            haut = v >= b.iloc[i][["Tirs", "Tirs reçus"]].max()
            ax.annotate(str(v), (i, v), xytext=(0, 13 if haut else -24), textcoords="offset points",
                        ha="center", size=17, weight="bold", color="#0B3B2A")
    ax.set_ylim(0, b[["Tirs", "Tirs reçus"]].max().max() + 4)
    ax.set_ylabel("Tirs par match", size=16)
    ax.tick_params(labelsize=16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=16)
    if mention:
        fig.text(0.99, 0.01, mention, ha="right", va="bottom", size=15, color="#0B3B2A")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


# ---------- 4. La page ----------
def virgule(nombre, chiffres=1):
    return f"{nombre:.{chiffres}f}".replace(".", ",")


def montrer(fig):
    st.pyplot(fig)
    plt.close(fig)


# Un réglage mal écrit ne casse pas la page : on prévient, puis on prend une valeur sûre.
couleurs = []
for nom, couleur, secours in [("COULEUR_1", COULEUR_1, "#1B7A45"), ("COULEUR_2", COULEUR_2, "#FF7A2F")]:
    if not is_color_like(couleur):
        st.warning(f"{nom} : la couleur « {couleur} » n'existe pas. Exemple correct : {secours}")
        couleur = secours
    couleurs.append(couleur)
liste_equipes = sorted(matchs["domicile"].unique())
mon_equipe = EQUIPE
if EQUIPE not in liste_equipes:
    st.warning(f"EQUIPE : « {EQUIPE} » n'est pas dans la liste. Les noms possibles : " + ", ".join(liste_equipes))
    mon_equipe = liste_equipes[0]

rouge, vert, bleu = to_rgb(couleurs[0])
clair = 0.299 * rouge + 0.587 * vert + 0.114 * bleu > 0.6
encre = "#0B3B2A" if clair else "#FFFFFF"
fond = "#%02x%02x%02x" % tuple(round(255 * c) for c in (rouge, vert, bleu))
titre_sans_balise = str(TITRE).replace("<", "‹").replace(">", "›")
st.markdown(f'<div style="background:{fond};color:{encre};padding:18px 22px;border-radius:12px;'
            f'font-size:30px;font-weight:800;line-height:1.2">{titre_sans_balise}</div>', unsafe_allow_html=True)

onglet_match, onglet_joueur, onglet_club = st.tabs(["Le match", "Le joueur", "Mon club"])

with onglet_match:
    equipe = st.selectbox("Équipe", liste_equipes, index=liste_equipes.index(mon_equipe))
    liste = matchs[(matchs["domicile"] == equipe) | (matchs["exterieur"] == equipe)]
    noms = {m.match_id: f"J{m.journee} · {m.domicile} {m.buts_dom}-{m.buts_ext} {m.exterieur}" for m in liste.itertuples()}
    # On ouvre sur le match de cette équipe qui a eu le plus de buts.
    plus_de_buts = int((liste["buts_dom"] + liste["buts_ext"]).to_numpy().argmax())
    choix = st.selectbox("Match", list(noms), index=plus_de_buts, format_func=noms.get)
    a_montrer = tirs[tirs["match_id"] == choix]
    # Fiche 097 : collez votre filtre juste sous cette ligne.
    match = matchs[matchs["match_id"] == choix].iloc[0]
    resume = []
    for nom, buts in [(match["domicile"], match["buts_dom"]), (match["exterieur"], match["buts_ext"])]:
        t = a_montrer[a_montrer["equipe"] == nom]
        resume.append({"Équipe": nom, "Score": buts, "Tirs": len(t), "xG": virgule(t["xg"].sum()),
                       "xG par tir": virgule(t["xg"].mean(), 2) if len(t) else "-"})
    st.table(pd.DataFrame(resume).set_index("Équipe"))
    montrer(carte_des_tirs(choix, couleurs[1], a_montrer))
    st.caption("Plus le rond est grand, plus le tir était dangereux.")
    absents = contre_son_camp(choix)
    if absents:
        st.caption(f"Buts contre son camp, absents de la carte : {absents}")
    montrer(courbe_xg(choix, a_montrer, couleurs))
    st.caption("Chaque marche est un tir. Un rond marque un but.")

with onglet_joueur:
    poste = st.selectbox("Poste", ["Attaquant", "Milieu", "Défenseur"])
    groupe = joueurs[(joueurs["poste"] == poste) & (joueurs["minutes"] >= 900)].sort_values("joueur")
    etiquettes = {j.joueur_id: f"{j.joueur} ({j.equipe})" for j in groupe.itertuples()}
    ids = list(etiquettes)
    de_mon_equipe = groupe[groupe["equipe"] == mon_equipe].sort_values("minutes", ascending=False)["joueur_id"]
    joueur_1 = st.selectbox("Joueur", ids, format_func=etiquettes.get,
                            index=ids.index(de_mon_equipe.iloc[0]) if len(de_mon_equipe) else 0)
    joueur_2 = st.selectbox("Comparer avec", [None] + [i for i in ids if i != joueur_1],
                            format_func=lambda i: etiquettes.get(i, "Personne"))
    montrer(radar(joueur_1, joueur_2, couleurs[1]))
    table = percentiles(poste).loc[[i for i in (joueur_1, joueur_2) if i is not None]].set_index("joueur")
    st.table(table[list(indicateurs)].rename(columns={k: v.replace("\n", " ") for k, v in indicateurs.items()}).T)
    st.caption(f"Comparaison avec {len(groupe)} joueurs du même poste, ramenés à 90 minutes, avec 900 minutes ou plus. "
               "80 veut dire : au moins aussi bien que 80 joueurs sur 100. Les minutes jouées sont estimées.")

with onglet_club:
    fichier = st.file_uploader("Votre feuille de saisie (.xlsx ou .csv)", type=["xlsx", "csv"])
    permanente = DOSSIER / "mon-club.xlsx"      # fiche 098 : votre feuille, déposée avec le projet
    mention = ""
    if fichier is not None:
        source, nom_du_fichier = fichier, fichier.name
    elif permanente.exists():
        source, nom_du_fichier = permanente, permanente.name
    else:
        source, nom_du_fichier = DOSSIER / "club-exemple.xlsx", "club-exemple.xlsx"
        mention = "Exemple inventé"
        st.info("**Exemple inventé.** Ces 5 matchs n'ont jamais eu lieu. Choisissez votre feuille pour voir votre club.")
    try:
        feuille = lire_feuille(source, nom_du_fichier)
    except Exception as erreur:
        conseil = str(erreur) if "Colonnes" in str(erreur) else "Enregistrez-la au format .xlsx, puis réessayez."
        st.error(f"Cette feuille ne s'ouvre pas. {conseil}")
        feuille = None
    if feuille is not None and feuille["match"].notna().sum() == 0:
        st.warning("Cette feuille est vide : notez au moins une action, puis enregistrez-la.")
        feuille = None
    if feuille is not None:
        soucis = controler(feuille)
        if len(soucis):
            st.warning(f"{len(soucis)} point(s) à vérifier dans votre feuille")
            st.dataframe(soucis, hide_index=True)
        liste_matchs = list(feuille["match"].dropna().unique())
        rencontre = st.selectbox("Votre match", liste_matchs, index=len(liste_matchs) - 1)
        montrer(carte_du_club(feuille, rencontre, mention, couleurs[1]))
        if len(liste_matchs) > 1:
            montrer(evolution_du_club(feuille, mention, couleurs))
        st.table(bilan_du_club(feuille))
        st.caption("Récupérations hautes : dans la moitié de terrain adverse. "
                   "Un numéro de maillot peut suffire à reconnaître un joueur : ne publiez rien sans accord.")

st.divider()
st.caption("Ligue 1, saison 2017-2018. Données : Pappalardo, L. et al. (2019), *A public data set of spatio-temporal "
           "match events in soccer competitions*, [Scientific Data 6:236](https://doi.org/10.1038/s41597-019-0247-7). "
           "Source : Wyscout. Licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.fr). "
           "Données modifiées : sélection, colonnes renommées, noms raccourcis, minutes estimées, xG calculés avec le modèle du cours.")

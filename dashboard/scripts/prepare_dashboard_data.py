"""prepare_dashboard_data.py — Preparación de datos del dashboard (build offline).

Este script se ejecuta UNA sola vez (o cada vez que cambien los insumos) y
deja en ``data/processed/`` todo lo que la aplicación necesita en ejecución,
de modo que el runtime no tenga que reproyectar geometrías ni recalcular
agregados en cada interacción.

Responsabilidades
-----------------
1. Cargar los insumos de ``data/raw/`` (parquet de predicciones, GeoJSON de
   NUTS de GISCO y los dos CSV de métricas/importancias).
2. Construir un mapa código -> nombre legible a partir del GeoJSON (todos los
   niveles NUTS) y enriquecer el parquet con ``geo_name`` y ``country_name``.
3. Filtrar el GeoJSON a NUTS-2 (LEVL_CODE == 2), **reproyectar EPSG:3035 ->
   EPSG:4326** (Leaflet/Folium trabajan en grados), simplificar ligeramente y
   marcar qué regiones tienen datos (``has_data``).
4. Precomputar la **media de referencia UE-27** por (sexo, edad, año) como
   promedio NO ponderado de las tasas nacionales de los 27 estados miembro.
5. Precomputar la **dispersión intra-país** (min/max/media/desv. típica de las
   NUTS-2) y la tasa nacional por (país, sexo, edad, año) para el panel
   territorial.
6. Escribir un ``manifest.json`` con el informe de conciliación geo<->datos,
   la validación de EU-27, la conversión de CRS y las versiones de librerías,
   para garantizar la reproducibilidad documentada en el anexo del TFM.

Uso
---
    python scripts/prepare_dashboard_data.py [opciones]

Opciones principales (ver --help):
    --simplify FLOAT     Tolerancia de simplificación en grados (0 = ninguna).
    --download           Descargar el GeoJSON de GISCO aunque no falte.
    --raw-dir / --processed-dir   Sobrescribir rutas por defecto.

Dependencias de build: pandas, pyarrow, shapely, pyproj (instalables por
wheels, sin GDAL). El runtime NO necesita shapely ni pyproj.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# Permite ejecutar el script desde cualquier directorio importando config.py
# desde la raíz del proyecto (este archivo vive en scripts/).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

logger = logging.getLogger("prepare_dashboard_data")


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )


def _human_size(path: Path) -> str:
    n = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


# ---------------------------------------------------------------------------
# 1. Carga de insumos
# ---------------------------------------------------------------------------
def load_geojson(raw_path: Path, force_download: bool, url: str) -> dict[str, Any]:
    """Carga el GeoJSON de GISCO; lo descarga si falta (o si se fuerza)."""
    if force_download or not raw_path.exists():
        if not raw_path.exists():
            logger.warning("GeoJSON no encontrado en %s", raw_path)
        logger.info("Descargando GeoJSON de GISCO: %s", url)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(url, raw_path)  # noqa: S310
            logger.info("GeoJSON descargado (%s)", _human_size(raw_path))
        except Exception as exc:  # pragma: no cover - depende de la red
            raise SystemExit(
                f"No se pudo descargar el GeoJSON ({exc}). "
                f"Descárguelo manualmente de {url} y colóquelo en {raw_path}."
            ) from exc

    with raw_path.open(encoding="utf-8") as fh:
        gj = json.load(fh)
    n_feats = len(gj.get("features", []))
    logger.info("GeoJSON cargado: %d features", n_feats)
    return gj


def build_name_map(geojson: dict[str, Any]) -> dict[str, str]:
    """Mapa NUTS_ID -> nombre legible (NAME_LATN) para todos los niveles."""
    name_map: dict[str, str] = {}
    for feat in geojson["features"]:
        props = feat.get("properties", {})
        code = props.get("NUTS_ID")
        name = props.get("NAME_LATN") or props.get("NUTS_NAME") or code
        if code:
            name_map[code] = name
    logger.info("Mapa de nombres construido: %d códigos", len(name_map))
    return name_map


# ---------------------------------------------------------------------------
# 2. Parquet runtime (enriquecido y con dtypes optimizados)
# ---------------------------------------------------------------------------
def build_dashboard_parquet(
    raw_parquet: Path, name_map: dict[str, str], out_path: Path
) -> pd.DataFrame:
    """Enriquece el parquet con nombres legibles y optimiza tipos."""
    df = pd.read_parquet(raw_parquet)
    logger.info("Parquet de insumo: %d filas x %d columnas", *df.shape)

    # Nombres legibles (categoría para ahorrar memoria).
    geo_str = df["geo"].astype(str)
    cc_str = df["country_code"].astype(str)
    df["geo_name"] = geo_str.map(name_map).fillna(geo_str).astype("category")
    df["country_name"] = cc_str.map(name_map).fillna(cc_str).astype("category")

    # Aviso si algún código no tuvo nombre (no debería, con el GeoJSON correcto).
    missing = sorted(set(geo_str) - set(name_map))
    if missing:
        logger.warning(
            "%d códigos geo sin nombre en el GeoJSON: %s",
            len(missing), missing[:10],
        )

    # Asegura categoría en 'split' (en el insumo llega como str/object).
    if df["split"].dtype != "category":
        df["split"] = df["split"].astype("category")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info(
        "Parquet runtime escrito: %s (%s, %d filas)",
        out_path.name, _human_size(out_path), len(df),
    )
    return df


# ---------------------------------------------------------------------------
# 3. GeoJSON NUTS-2 reproyectado, simplificado y anotado
# ---------------------------------------------------------------------------
def build_nuts2_geojson(
    geojson: dict[str, Any],
    data_codes: set[str],
    out_path: Path,
    simplify_tol: float,
    precision: int,
) -> dict[str, Any]:
    """Filtra a NUTS-2, reproyecta 3035->4326, simplifica y marca has_data.

    Devuelve un diccionario con estadísticas de conciliación para el manifest.
    """
    # Importación local: shapely/pyproj solo se necesitan en build-time.
    from pyproj import Transformer
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as shp_transform

    transformer = Transformer.from_crs(
        config.CRS_SOURCE, config.CRS_TARGET, always_xy=True
    )

    def reproject(geom):
        return shp_transform(transformer.transform, geom)

    def round_coords(obj):
        """Redondea recursivamente las coordenadas de un GeoJSON geometry."""
        if isinstance(obj, (int, float)):
            return round(obj, precision)
        return [round_coords(x) for x in obj]

    n2_features = [
        f for f in geojson["features"] if f["properties"].get("LEVL_CODE") == 2
    ]
    geo_codes = {f["properties"]["NUTS_ID"] for f in n2_features}

    out_features = []
    for feat in n2_features:
        props = feat["properties"]
        code = props["NUTS_ID"]
        geom = shape(feat["geometry"])
        geom = reproject(geom)
        if simplify_tol and simplify_tol > 0:
            geom = geom.simplify(simplify_tol, preserve_topology=True)
        gj_geom = mapping(geom)
        gj_geom["coordinates"] = round_coords(gj_geom["coordinates"])

        out_features.append({
            "type": "Feature",
            # Propiedades mínimas: lo que el mapa necesita para tooltip y join.
            "properties": {
                "NUTS_ID": code,
                "NAME": props.get("NAME_LATN") or props.get("NUTS_NAME") or code,
                "CNTR_CODE": props.get("CNTR_CODE"),
                "has_data": int(code in data_codes),
            },
            "geometry": gj_geom,
        })

    # GeoJSON RFC-7946: CRS por defecto WGS84; se omite el miembro 'crs'.
    fc = {"type": "FeatureCollection", "features": out_features}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(fc, fh, ensure_ascii=False, separators=(",", ":"))

    matched = data_codes & geo_codes
    stats = {
        "nuts2_en_datos": len(data_codes),
        "nuts2_en_geojson": len(geo_codes),
        "coinciden": len(matched),
        "en_datos_sin_geometria": sorted(data_codes - geo_codes),
        "en_geojson_sin_datos": len(geo_codes - data_codes),
        "simplify_tolerance": simplify_tol,
    }
    logger.info(
        "GeoJSON NUTS-2 escrito: %s (%s, %d regiones; %d con datos, %d sin datos)",
        out_path.name, _human_size(out_path),
        len(out_features), len(matched), len(geo_codes - data_codes),
    )
    if stats["en_datos_sin_geometria"]:
        logger.warning(
            "Regiones en datos SIN geometría: %s",
            stats["en_datos_sin_geometria"],
        )
    return stats


# ---------------------------------------------------------------------------
# 4. Media de referencia UE-27
# ---------------------------------------------------------------------------
def build_eu_reference(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Media UE-27 por (sexo, edad, año): promedio NO ponderado de las tasas
    nacionales de los 27 estados miembro.

    Nota metodológica: es una media simple entre países (cada estado pesa
    igual), no ponderada por población —los datos no incluyen ponderaciones—.
    Se registra ``n_countries`` para transparencia cuando faltan países.
    """
    eu = df[
        (df["geo_level"] == "country")
        & (df["country_code"].astype(str).isin(config.EU27))
    ]
    ref = (
        eu.groupby(["sex", "age", "year"], observed=True)["unemp_rate"]
        .agg(eu27_mean="mean", n_countries="size")
        .reset_index()
    )
    ref["eu27_mean"] = ref["eu27_mean"].round(3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref.to_parquet(out_path, index=False)
    logger.info(
        "Referencia UE-27 escrita: %s (%d combinaciones sexo x edad x año)",
        out_path.name, len(ref),
    )
    return ref


# ---------------------------------------------------------------------------
# 5. Estadísticos por país (dispersión intra-país + tasa nacional)
# ---------------------------------------------------------------------------
def build_country_stats(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Por (país, sexo, edad, año): min/max/media/desv. de sus NUTS-2 y la
    tasa nacional, para el panel de contexto territorial.
    """
    n2 = df[df["geo_level"] == "nuts2"]
    disp = (
        n2.groupby(["country_code", "sex", "age", "year"], observed=True)[
            "unemp_rate"
        ]
        .agg(
            n2_min="min", n2_max="max", n2_mean="mean",
            n2_std="std", n2_count="count",
        )
        .reset_index()
    )

    nat = (
        df[df["geo_level"] == "country"][
            ["country_code", "sex", "age", "year", "unemp_rate"]
        ]
        .rename(columns={"unemp_rate": "national_rate"})
    )
    stats = disp.merge(
        nat, on=["country_code", "sex", "age", "year"], how="left"
    )
    for col in ("n2_min", "n2_max", "n2_mean", "n2_std", "national_rate"):
        stats[col] = stats[col].round(3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats.to_parquet(out_path, index=False)
    logger.info(
        "Estadísticos de país escritos: %s (%d combinaciones)",
        out_path.name, len(stats),
    )
    return stats


# ---------------------------------------------------------------------------
# 6. Validación EU-27 y manifest
# ---------------------------------------------------------------------------
def validate_eu27(geojson: dict[str, Any]) -> dict[str, Any]:
    """Compara el conjunto EU-27 de config con el flag EU_STAT del GeoJSON."""
    flagged = {
        p["properties"]["CNTR_CODE"]
        for p in geojson["features"]
        if p["properties"].get("LEVL_CODE") == 0
        and p["properties"].get("EU_STAT") == "T"
    }
    cfg = set(config.EU27)
    ok = flagged == cfg
    res = {
        "coincide_con_flag_EU_STAT": ok,
        "en_config_no_en_flag": sorted(cfg - flagged),
        "en_flag_no_en_config": sorted(flagged - cfg),
        "n_eu27": len(cfg),
    }
    if ok:
        logger.info("Validación EU-27 OK: coincide con EU_STAT='T' del GeoJSON")
    else:
        logger.warning("Validación EU-27 con discrepancias: %s", res)
    return res


def _versions() -> dict[str, str]:
    import platform
    import pyarrow
    import pyproj
    import shapely
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "shapely": shapely.__version__,
        "pyproj": pyproj.__version__,
    }


def write_manifest(
    out_path: Path,
    df: pd.DataFrame,
    geo_stats: dict[str, Any],
    eu_validation: dict[str, Any],
    eu_ref: pd.DataFrame,
    country_stats: pd.DataFrame,
) -> None:
    """Escribe el informe de build (reproducibilidad para el anexo del TFM)."""
    countries = sorted(df["country_code"].astype(str).unique())
    manifest = {
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versiones": _versions(),
        "crs": {"origen": config.CRS_SOURCE, "destino": config.CRS_TARGET},
        "dataset": {
            "filas": int(len(df)),
            "columnas": list(df.columns),
            "anios": [int(df["year"].min()), int(df["year"].max())],
            "entidades_geo": int(df["geo"].nunique()),
            "por_nivel": df.groupby("geo_level", observed=True)["geo"]
            .nunique().to_dict(),
            "paises": len(countries),
            "cohortes_sexo": sorted(df["sex"].astype(str).unique()),
            "cohortes_edad": sorted(df["age"].astype(str).unique()),
            "split_por_anio": pd.crosstab(df["year"], df["split"]).to_dict(),
        },
        "conciliacion_nuts2": geo_stats,
        "validacion_eu27": eu_validation,
        "eu_reference_filas": int(len(eu_ref)),
        "country_stats_filas": int(len(country_stats)),
        "paises_no_ue_presentes": sorted(set(countries) - set(config.EU27)),
        "artefactos": {
            p.name: _human_size(p)
            for p in (
                config.PROC_PARQUET, config.PROC_GEOJSON,
                config.PROC_EU_REF, config.PROC_COUNTRY_STATS,
            )
            if p.exists()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    logger.info("Manifest escrito: %s", out_path.name)


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Preparación de datos del dashboard de desempleo juvenil UE.",
    )
    p.add_argument("--raw-dir", type=Path, default=config.RAW_DIR,
                   help="Directorio de insumos (por defecto: data/raw).")
    p.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR,
                   help="Directorio de salida (por defecto: data/processed).")
    p.add_argument("--simplify", type=float, default=config.GEOM_SIMPLIFY_TOLERANCE,
                   help="Tolerancia de simplificación en grados (0 = ninguna).")
    p.add_argument("--download", action="store_true",
                   help="Forzar descarga del GeoJSON desde GISCO.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = parse_args(argv)

    # Resolución de rutas (permite overrides por CLI).
    raw_parquet = args.raw_dir / config.RAW_PARQUET.name
    raw_geojson = args.raw_dir / config.RAW_GEOJSON.name
    proc = args.processed_dir
    proc.mkdir(parents=True, exist_ok=True)

    logger.info("=== Preparación de datos del dashboard ===")
    logger.info("Insumos: %s", args.raw_dir)
    logger.info("Salida:  %s", proc)

    if not raw_parquet.exists():
        raise SystemExit(f"Falta el parquet de insumo: {raw_parquet}")

    # 1. GeoJSON + mapa de nombres
    geojson = load_geojson(raw_geojson, args.download, config.GISCO_GEOJSON_URL)
    name_map = build_name_map(geojson)

    # 2. Parquet runtime enriquecido
    df = build_dashboard_parquet(
        raw_parquet, name_map, proc / config.PROC_PARQUET.name
    )
    data_n2 = set(df[df["geo_level"] == "nuts2"]["geo"].astype(str).unique())

    # 3. GeoJSON NUTS-2 reproyectado
    geo_stats = build_nuts2_geojson(
        geojson, data_n2, proc / config.PROC_GEOJSON.name,
        simplify_tol=args.simplify, precision=config.GEOM_COORD_PRECISION,
    )

    # 4-5. Agregados precomputados
    eu_ref = build_eu_reference(df, proc / config.PROC_EU_REF.name)
    country_stats = build_country_stats(df, proc / config.PROC_COUNTRY_STATS.name)

    # 6. Validación + manifest
    eu_validation = validate_eu27(geojson)
    write_manifest(
        proc / config.PROC_MANIFEST.name,
        df, geo_stats, eu_validation, eu_ref, country_stats,
    )

    logger.info("=== Preparación completada correctamente ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

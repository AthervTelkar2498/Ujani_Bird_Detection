"""
PakshiDrishti v2.0 — Species Registry Seeder
All 16 species from Ujani Dam bird monitoring dataset.
Auto-seeds MongoDB species_registry collection.

Run: python backend/seed_species.py
"""

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.database import connect_db, get_db, close_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SPECIES_DATA = [
    # ═══════════════════════════════════════════════════════════
    # RAPTORS (Accipitridae)
    # ═══════════════════════════════════════════════════════════
    {
        "code": "BHK",
        "common_name": "Bramhiny Kite",
        "scientific_name": "Haliastur indus",
        "family": "Accipitridae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Coastal areas, wetlands, rivers, Ujani Dam backwaters",
        "behaviour_notes": "Resident species. Excellent soaring raptor, often seen "
                          "circling over water. Scavenges dead fish and carrion. "
                          "Occasionally kleptoparasitises other raptors.",
    },
    {
        "code": "GSE",
        "common_name": "Greater Spotted Eagle",
        "scientific_name": "Clanga clanga",
        "family": "Accipitridae",
        "is_priority": True,
        "conservation_status": "Vulnerable (VU)",
        "habitat": "Wetlands, river floodplains, flooded croplands, Ujani Dam",
        "behaviour_notes": "Winter migrant Oct–Mar. Hunts from low soaring flights "
                          "over shallow water. Feeds on fish, frogs, small birds. "
                          "Known kleptoparasite — steals prey from other raptors.",
    },
    {
        "code": "WMH",
        "common_name": "Western Marsh Harrier",
        "scientific_name": "Circus aeruginosus",
        "family": "Accipitridae",
        "is_priority": True,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Marshes, reedbeds, wet grasslands, Ujani Dam wetlands",
        "behaviour_notes": "Winter migrant. Low soaring hunter that quarters over "
                          "marshes and reedbeds. Hunts small mammals, frogs, and "
                          "waterbirds. Characteristic V-shaped wing profile in flight.",
    },

    # ═══════════════════════════════════════════════════════════
    # ANATIDAE (Ducks, Geese, Swans)
    # ═══════════════════════════════════════════════════════════
    {
        "code": "BHG",
        "common_name": "Bar-headed Goose",
        "scientific_name": "Anser indicus",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "High-altitude lakes, marshes, riverbanks, Ujani Dam",
        "behaviour_notes": "Famous for migrating over the Himalayas. Winter visitor "
                          "at Ujani Dam. Primarily ground foraging on grasses and "
                          "aquatic vegetation. Gregarious, forms large flocks.",
    },
    {
        "code": "CPO",
        "common_name": "Common Pochard",
        "scientific_name": "Aythya ferina",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Vulnerable (VU)",
        "habitat": "Deep freshwater lakes, reservoirs, Ujani Dam",
        "behaviour_notes": "Diving duck that feeds on aquatic plants, seeds, and "
                          "small invertebrates. Winter visitor. Dives to 2–3m depth. "
                          "Often seen resting on open water in large rafts.",
    },
    {
        "code": "CSH",
        "common_name": "Common Shelduck",
        "scientific_name": "Tadorna tadorna",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Mudflats, estuaries, shallow lakes, Ujani Dam shores",
        "behaviour_notes": "Ground feeder that sifts mud and shallow water for "
                          "invertebrates. Distinctive upright posture when alert. "
                          "Often found in pairs or small family groups.",
    },
    {
        "code": "CPG",
        "common_name": "Cotton Pygmy-Goose",
        "scientific_name": "Nettapus coromandelianus",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Freshwater lakes with lotus and water lilies, Ujani Dam",
        "behaviour_notes": "Smallest Asian goose. Excellent percher — often sits on "
                          "floating vegetation and branches. Feeds on aquatic plants "
                          "and seeds. Strong flier despite small size.",
    },
    {
        "code": "EWG",
        "common_name": "Eurasian Wigeon",
        "scientific_name": "Mareca penelope",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Shallow freshwater lakes, marshes, flooded grasslands, Ujani Dam",
        "behaviour_notes": "Winter migrant. Primarily a grazer — feeds on grasses and "
                          "aquatic vegetation at water's edge. Gregarious, often seen "
                          "in large flocks with other duck species.",
    },
    {
        "code": "FDK",
        "common_name": "Ferruginous Duck",
        "scientific_name": "Aythya nyroca",
        "family": "Anatidae",
        "is_priority": True,
        "conservation_status": "Near Threatened (NT)",
        "habitat": "Freshwater marshes, shallow lakes with dense vegetation, Ujani Dam",
        "behaviour_notes": "Diving duck that prefers well-vegetated shallow waters. "
                          "Feeds on seeds, roots, and aquatic invertebrates. Winter "
                          "visitor. Often shy, staying near reed cover.",
    },
    {
        "code": "GDW",
        "common_name": "Gadwall",
        "scientific_name": "Mareca strepera",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Shallow freshwater lakes, marshes, Ujani Dam",
        "behaviour_notes": "Dabbling duck. Feeds by upending and surface-feeding on "
                          "aquatic plants. Often steals food from diving ducks "
                          "(kleptoparasitism). Winter visitor to Ujani.",
    },
    {
        "code": "GGN",
        "common_name": "Garganey",
        "scientific_name": "Spatula querquedula",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Shallow freshwater lakes, flooded grasslands, Ujani Dam",
        "behaviour_notes": "Small dabbling duck. Summer breeding migrant. Feeds on "
                          "seeds, aquatic plants, and small invertebrates by surface "
                          "sifting. Often in small, dispersed groups.",
    },
    {
        "code": "GLG",
        "common_name": "Graylag Goose",
        "scientific_name": "Anser anser",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Marshes, lakes, flooded fields, Ujani Dam",
        "behaviour_notes": "Ancestor of most domestic geese. Winter visitor. Feeds "
                          "by grazing on land and dabbling in water. Highly "
                          "gregarious, forms large roosting flocks at dusk.",
    },
    {
        "code": "GWG",
        "common_name": "Greater White-fronted Goose",
        "scientific_name": "Anser albifrons",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Wetlands, lakes, agricultural fields, Ujani Dam",
        "behaviour_notes": "Rare winter visitor to western India. Grazes on grasses "
                          "and grain. Named for white patch at base of bill. Often "
                          "found mixed in with Graylag Goose flocks.",
    },
    {
        "code": "GWT",
        "common_name": "Green-winged Teal",
        "scientific_name": "Anas crecca",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Shallow freshwater wetlands, mudflats, Ujani Dam edges",
        "behaviour_notes": "Smallest dabbling duck. Feeds on seeds, algae, and "
                          "small invertebrates by surface sifting. Highly agile "
                          "flier. Winter visitor in large numbers.",
    },
    {
        "code": "ISBD",
        "common_name": "Indian Spot-billed Duck",
        "scientific_name": "Anas poecilorhyncha",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Freshwater lakes, marshes, paddy fields, Ujani Dam",
        "behaviour_notes": "Resident species. Dabbling duck that feeds on aquatic "
                          "plants, grains, and insects. Named for red spots at "
                          "base of bill. Breeds year-round near Ujani.",
    },
    {
        "code": "KBD",
        "common_name": "Knob-billed Duck",
        "scientific_name": "Sarkidiornis melanotos",
        "family": "Anatidae",
        "is_priority": False,
        "conservation_status": "Least Concern (LC)",
        "habitat": "Freshwater lakes, marshes, flooded grasslands, Ujani Dam",
        "behaviour_notes": "Large, distinctive duck with a fleshy knob on the bill "
                          "(breeding males). Perches in trees — unusual for ducks. "
                          "Feeds on aquatic plants, grains, and small fish.",
    },
]


async def seed():
    await connect_db()
    db = get_db()
    col = db["species_registry"]

    for sp in SPECIES_DATA:
        existing = await col.find_one({"code": sp["code"]})
        if existing:
            await col.replace_one({"code": sp["code"]}, sp)
            logger.info("Updated: %s (%s)", sp["common_name"], sp["code"])
        else:
            await col.insert_one(sp)
            logger.info("Inserted: %s (%s)", sp["common_name"], sp["code"])

    total = await col.count_documents({})
    logger.info("Species registry: %d entries", total)
    await close_db()


if __name__ == "__main__":
    asyncio.run(seed())

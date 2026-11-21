package cz.hoppy.vtuber

import android.content.Context

/**
 * Postavy ve VTuberovi. Obě mají stejnou kostru (jména kostí) a obličejové uzly Face_*,
 * takže fungují stejné funkce: tracking, animace, pružné uši a ocásek, efekty, mluvení, výrazy.
 *
 * Rozdíly jsou tady:
 *  - eyeCX/eyeCY: kolem čeho se mžourají oči (Hoppy má oči jako samostatné uzly, Copper namalované)
 *  - mouthScales: jestli se otevřená pusa zvětšuje podle čelisti (Copperova je nálepka na kulaté hlavě)
 *  - outfits: oblečky jsou šité na Hoppy
 *  - fxScale/fxOffset: Copper má relativně 1,55× větší hlavu – efekty (srdíčka, mrkev, kapky) se zvětší
 *    a posunou na jeho obličej (offset je v prostoru hlavy, vypočtený z polohy očí)
 */
enum class Character(
    val model: String,
    val label: String,
    val emoji: String,
    val eyeCX: Float,
    val eyeCY: Float,
    val mouthScales: Boolean,
    val outfits: Boolean,
    val customBlush: Boolean,
    val fxScale: Float,
    val fxOffset: FloatArray,
    val credit: String?,
) {
    HOPPY("models/hoppy.glb", "Hoppy", "🐰", 0.065f, 0.1425f, true, true, true, 1f, floatArrayOf(0f, 0f, 0f), null),
    COPPER("models/copper.glb", "Copper", "🦊", 0f, 0f, false, false, false, 1.55f, floatArrayOf(0f, -0.110f, -0.021f),
        "Model „Copper“ od 457R4L_xX (Sketchfab), licence CC BY 4.0");

    companion object {
        /** Postava zvolená ve VTuberovi (Mazlíček je vždy Hoppy). */
        fun current(c: Context): Character =
            runCatching { valueOf(Prefs.get(c).getString("character", "HOPPY")!!) }.getOrDefault(HOPPY)
                .let { if (it != HOPPY && !exists(c, it)) HOPPY else it }

        fun set(c: Context, ch: Character) = Prefs.get(c).edit().putString("character", ch.name).apply()

        /** Copper je jen ve VTuber APK (v Mazlíčkovi model chybí). */
        fun exists(c: Context, ch: Character) = runCatching { c.assets.open(ch.model).close(); true }.getOrDefault(false)

        fun available(c: Context) = values().filter { exists(c, it) }
    }
}

import json

try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    HAS_INDIC = True
except ImportError:
    HAS_INDIC = False


class BrahmiTransliterationEngine:

    def __init__(self, mapping_json_path="data/labels_map.json"):
        """Loads label mappings."""
        try:
            with open(mapping_json_path, "r", encoding="utf-8") as f:
                self.mapping = json.load(f)
        except Exception:
            self.mapping = {}

    def _get_char_info(self, pred_id):
        """Flexible label lookup for Hugging Face class outputs."""
        pred_str = str(pred_id).strip()

        if pred_str in self.mapping:
            return self.mapping[pred_str]

        if pred_str.startswith("LABEL_"):
            clean_id = pred_str.replace("LABEL_", "")
            if clean_id in self.mapping:
                return self.mapping[clean_id]

        try:
            idx = int(pred_str)
            keys = list(self.mapping.keys())
            if 0 <= idx < len(keys):
                return self.mapping[keys[idx]]
        except ValueError:
            pass

        return {"devanagari": pred_str, "iast": pred_str}

    def _to_iast(self, devanagari_str):
        """Converts Devanagari string to clean Romanized IAST phonetics."""
        if not devanagari_str:
            return ""
        if HAS_INDIC:
            try:
                return transliterate(
                    devanagari_str, sanscript.DEVANAGARI, sanscript.IAST
                )
            except Exception:
                return devanagari_str
        return devanagari_str

    def reconstruct_text(
        self,
        predictions,
        bounding_boxes,
        word_gap_px=30,
        line_threshold_px=65,
    ):
        """Sorts boxes into horizontal lines (top-to-bottom) and words (left-to-right)."""
        if not bounding_boxes or not predictions:
            return "", ""

        items = list(zip(bounding_boxes, predictions))

        items_sorted_y = sorted(items, key=lambda item: item[0][1])

        lines = []
        for item in items_sorted_y:
            box, pred_id = item
            y_center = box[1] + (box[3] / 2)

            placed = False
            for line in lines:
                line_y_centers = [b[1] + (b[3] / 2) for b, _ in line]
                avg_line_y = sum(line_y_centers) / len(line_y_centers)

                if abs(y_center - avg_line_y) <= line_threshold_px:
                    line.append(item)
                    placed = True
                    break

            if not placed:
                lines.append([item])

        lines = sorted(
            lines,
            key=lambda line: sum(b[1] + (b[3] / 2) for b, _ in line) / len(line),
        )

        devanagari_lines = []
        iast_lines = []

        for line in lines:
            line_sorted_x = sorted(line, key=lambda item: item[0][0])

            dev_words = []
            iast_words = []

            curr_dev = ""
            curr_iast = ""

            for idx, ((x, y, w, h), pred_id) in enumerate(line_sorted_x):
                char_info = self._get_char_info(pred_id)

                if isinstance(char_info, dict):
                    dev_char = char_info.get(
                        "devanagari", char_info.get("character", str(pred_id))
                    )
                    if (
                        "iast" in char_info
                        and char_info["iast"] != char_info.get("devanagari")
                    ):
                        iast_char = char_info["iast"]
                    else:
                        iast_char = self._to_iast(dev_char)
                else:
                    dev_char = str(char_info)
                    iast_char = self._to_iast(dev_char)

                curr_dev += dev_char
                curr_iast += iast_char

                if idx < len(line_sorted_x) - 1:
                    next_x = line_sorted_x[idx + 1][0][0]
                    if (next_x - (x + w)) > word_gap_px:
                        dev_words.append(curr_dev)
                        iast_words.append(curr_iast)
                        curr_dev = ""
                        curr_iast = ""

            if curr_dev:
                dev_words.append(curr_dev)
                iast_words.append(curr_iast)

            devanagari_lines.append(" ".join(dev_words))
            iast_lines.append(" ".join(iast_words))

        return "\n".join(devanagari_lines), "\n".join(iast_lines)
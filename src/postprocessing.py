import re

class EpigraphicalWordSegmenter:
    def __init__(self):
        pass

    def segment_iast(self, raw_iast: str) -> str:
        """
        Segments continuous IAST text into distinct words based on epigraphical case endings.
        """
        if not raw_iast or not raw_iast.strip():
            return ""

        clean_text = re.sub(r'[^a-zA-ZāīūṛṝḷḹṅñṇṁḥṭḍśṣĀĪŪṚḸ]', '', raw_iast)

        pattern = r'(ṁ|ṃ|aṁ|eṣu|asa|ya|ena|ānāṁ|āi|ani|se|namo|siddhaṁ)'
        segmented = re.sub(pattern, r'\1 ', clean_text)
        
        return re.sub(r'\s+', ' ', segmented).strip()
import math
from collections import defaultdict, deque
import numpy as np

class FishCounter:
    def __init__(self, collision_cooldown=30, freeze_threshold=3, min_track_length=8):
        self._seen = set()                     # Kesin olarak sayılan ID'ler
        self.track_history = defaultdict(lambda: deque(maxlen=30))  # Daha uzun geçmiş
        self.collision_zones = []              # O anki çakışma bölgeleri
        self.collision_frames = {}             # {zone_hash: frame_num}
        self.freeze_counting = False           # Sayım donduruldu mu?
        self.freeze_start_frame = 0            # Dondurmanın başladığı kare
        self.collision_cooldown = collision_cooldown
        self.freeze_threshold = freeze_threshold
        self.collision_counter = 0
        self.current_frame = 0
        self.min_track_length = min_track_length  # Minimum takip uzunluğu
        
        # Yeni eklemeler
        self.last_known_positions = {}  # {track_id: bbox}
        self.active_tracks = set()       # Aktif takip ID'leri
        self.exit_threshold = 5          # Çıkış sayımı için minimum frame
        self.frame_size = (1280, 720)    # Varsayılan çözünürlük

    def update(self, current_tracks):
        self.current_frame += 1
        current_ids = set(current_tracks.keys())
        disappeared_ids = self.active_tracks - current_ids
        
        # 1) Kaybolan balıkları işle (ekran kenarından çıkanlar)
        for tid in disappeared_ids:
            if tid not in self._seen and len(self.track_history[tid]) >= self.exit_threshold:
                last_bbox = self.track_history[tid][-1]
                if self._is_near_edge(last_bbox):
                    self._seen.add(tid)
        
        self.active_tracks = current_ids
        
        # 2) O anki çarpışma bölgelerini hesapla
        self._compute_collision_zones(current_tracks)  # Bu metod eklenmiş olmalı
        
        # 3) Çarpışma öncesi pozisyonları kaydet
        self._record_pre_collision_positions(current_tracks)

        # 4) Çarpışma geçmişine ve eşiklere bakarak dondurmayı güncelle
        self._update_freeze_status()

        # 5) Tüm aktif track'leri işleyelim
        for tid, data in current_tracks.items():
            bbox = data["bbox"]
            self.track_history[tid].append(bbox)
            track_length = len(self.track_history[tid])

            # Zaten saydıysak atla
            if tid in self._seen:
                continue

            # Ekran kenarındaki kısa süreli balıklar için özel işlem
            if track_length < self.min_track_length and self._is_near_edge(bbox):
                self._seen.add(tid)
                continue

            # Normal koşullar için sayma mantığı
            if track_length >= self.min_track_length:
                if not (self._is_in_collision_zone(bbox) or self._is_near_recent_collision(bbox)):
                    if self._is_stable_track(tid):
                        self._seen.add(tid)

        # 6) Eski kayıtları temizle
        self._cleanup_collision_frames()
        self._cleanup_position_records()

    def get_total(self):
        return len(self._seen)

    # ——————————— İç Metodlar ——————————— #
    
    def _record_pre_collision_positions(self, current_tracks):
        """
        Çarpışma anından hemen önceki pozisyonları kaydeder.
        Bu pozisyonlar çarpışma sonrası ID eşleştirmesi için kullanılır.
        """
        for tid, data in current_tracks.items():
            # Sadece çarpışma bölgesindeki ve henüz kaydedilmemiş track'ler
            if self._is_in_collision_zone(data["bbox"]) and tid not in self.last_known_positions:
                # En az 5 frame geçmişi olan track'ler için
                if len(self.track_history[tid]) >= 5:
                    # Çarpışmadan 5 frame önceki pozisyonu kaydet
                    self.last_known_positions[tid] = self.track_history[tid][-5]

    def _cleanup_position_records(self):
        """Eski pozisyon kayıtlarını temizler"""
        max_age = 100  # Maksimum kayıt yaşı (frame cinsinden)
        to_remove = []
        
        for tid, position in self.last_known_positions.items():
            # Eğer track artık aktif değilse veya çok eskiyse
            if tid not in self.track_history or len(self.track_history[tid]) == 0:
                to_remove.append(tid)
            else:
                # Pozisyonun kaydedildiği yaklaşık frame numarası
                recorded_frame = self.current_frame - (len(self.track_history[tid]) - 5)
                if (self.current_frame - recorded_frame) > max_age:
                    to_remove.append(tid)
        
        for tid in to_remove:
            del self.last_known_positions[tid]

    def _compute_collision_zones(self, current_tracks):
        """Çarpışma bölgelerini hesaplar - EKSİK METOD EKLENDİ"""
        self.collision_zones = []
        bboxes = [d["bbox"] for d in current_tracks.values()]
        
        for i in range(len(bboxes)):
            for j in range(i+1, len(bboxes)):
                iou = self.calculate_iou(bboxes[i], bboxes[j])
                distance = self.calculate_centroid_distance(bboxes[i], bboxes[j])
                
                # Hem IoU hem de merkezler arası mesafeye göre çarpışma tespiti
                if iou > 0.1 or distance < 50:  # 50 piksel mesafe eşiği
                    # Çarpışma bölgesini genişlet
                    x1 = min(bboxes[i][0], bboxes[j][0])
                    y1 = min(bboxes[i][1], bboxes[j][1])
                    x2 = max(bboxes[i][2], bboxes[j][2])
                    y2 = max(bboxes[i][3], bboxes[j][3])
                    
                    # Bölgeyi biraz genişlet
                    padding = 30
                    zone = (
                        max(0, x1 - padding),
                        max(0, y1 - padding),
                        min(1280, x2 + padding),  # Config'teki frame_size kullanılabilir
                        min(720, y2 + padding)
                    )
                    
                    self.collision_zones.append(zone)
                    self.collision_frames[hash(zone)] = self.current_frame

    def _update_freeze_status(self):
        if self.collision_zones:
            self.collision_counter += 1
            if self.collision_counter >= self.freeze_threshold and not self.freeze_counting:
                self.freeze_counting = True
                self.freeze_start_frame = self.current_frame
        else:
            if not self.freeze_counting:
                self.collision_counter = max(0, self.collision_counter - 1)

        if self.freeze_counting and (self.current_frame - self.freeze_start_frame) >= self.collision_cooldown:
            self.freeze_counting = False
            self.collision_counter = 0

    def _is_in_collision_zone(self, bbox):
        if not self.collision_zones:
            return False
            
        bbox_center = self.get_center(bbox)
        for cz in self.collision_zones:
            cz_center = self.get_center(cz)
            distance = self.calculate_distance(bbox_center, cz_center)
            cz_radius = max(cz[2]-cz[0], cz[3]-cz[1]) / 2
            
            # Merkez mesafesi + bbox boyutu dikkate alınarak genişletilmiş bölge
            if distance < (cz_radius + 50):  # 50 piksel buffer
                return True
        return False

    def _is_near_recent_collision(self, bbox):
        if not self.collision_frames:
            return False
            
        bbox_center = self.get_center(bbox)
        for zone_hash, frame_num in list(self.collision_frames.items()):
            if (self.current_frame - frame_num) <= self.collision_cooldown:
                # Bu kısımda detaylı bir kontrol yapabilirsiniz
                # Şimdilik sadece zaman kontrolü yapılıyor
                return True
                
        return False

    def _is_stable_track(self, tid):
        """Takibin stabil olup olmadığını kontrol et (daha esnek)"""
        history = list(self.track_history[tid])
        if len(history) < 5:  # Daha düşük eşik
            return True  # Kısa geçmişler için varsayılan olarak stabil kabul et
            
        # Hareket yönü tutarlılığını kontrol et
        directions = []
        for i in range(1, len(history)):
            prev_center = self.get_center(history[i-1])
            curr_center = self.get_center(history[i])
            dx = curr_center[0] - prev_center[0]
            dy = curr_center[1] - prev_center[1]
            directions.append((dx, dy))
        
        # Yön değişimlerini hesapla
        dir_changes = 0
        for i in range(1, len(directions)):
            dot_product = directions[i][0]*directions[i-1][0] + directions[i][1]*directions[i-1][1]
            if dot_product < 0:  # Yön değişimi
                dir_changes += 1
        
        # Çok fazla yön değişimi varsa stabil değil
        if dir_changes > len(directions) * 0.7:  # %70'den fazla yön değişimi
            return False
            
        return True

    def _cleanup_collision_frames(self):
        to_del = [h for h, f in self.collision_frames.items()
                  if (self.current_frame - f) > self.collision_cooldown * 2]  # Daha uzun süre sakla
        for h in to_del:
            del self.collision_frames[h]

    def _is_near_edge(self, bbox):
        """Balık ekran kenarında mı kontrol eder"""
        w, h = self.frame_size
        center_x, center_y = self.get_center(bbox)
        
        # Ekran kenarlarına yakınlık toleransı
        edge_threshold = 50  # piksel
        
        # Kenar kontrolleri
        near_left = center_x < edge_threshold
        near_right = center_x > w - edge_threshold
        near_top = center_y < edge_threshold
        near_bottom = center_y > h - edge_threshold
        
        return near_left or near_right or near_top or near_bottom

    # ——————————— Yardımcı Statik Metodlar ——————————— #

    @staticmethod
    def calculate_iou(b1, b2):
        x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (b1[2]-b1[0])*(b1[3]-b1[1])
        a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
        return inter / (a1 + a2 - inter + 1e-6)

    @staticmethod
    def calculate_centroid_distance(b1, b2):
        c1 = FishCounter.get_center(b1)
        c2 = FishCounter.get_center(b2)
        return math.hypot(c1[0] - c2[0], c1[1] - c2[1])

    @staticmethod
    def calculate_distance(c1, c2):
        return math.hypot(c1[0] - c2[0], c1[1] - c2[1])

    @staticmethod
    def get_center(bbox):
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
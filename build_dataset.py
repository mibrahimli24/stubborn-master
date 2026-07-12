import os
import librosa
import numpy as np

def compile_production_matrix():
    base_dir = "dataset"
    genres = ["hiphop", "edm", "acoustic", "metal"]
    
    # Standardized target industry decibel definitions
    TARGET_CURVES = {
        "hiphop": [-14.0, -16.0, -19.0, -22.0, -26.0, -29.0, -31.0, -33.0, -34.0, -34.5, -35.0, -35.5, -36.0, -36.5, -37.0, -37.5, -38.0, -39.0, -41.0, -43.0],
        "edm": [-16.0, -17.0, -19.0, -21.5, -24.0, -27.0, -29.0, -31.0, -32.0, -32.5, -33.0, -33.5, -34.0, -34.5, -35.0, -36.0, -37.0, -38.5, -41.0, -44.0],
        "acoustic": [-23.0, -24.0, -24.5, -25.0, -25.5, -26.0, -26.5, -27.0, -27.5, -28.0, -29.0, -30.0, -31.0, -32.0, -33.0, -34.0, -35.5, -37.0, -38.5, -40.0],
        "metal": [-18.0, -19.0, -21.0, -23.0, -24.5, -25.5, -26.0, -26.5, -27.0, -27.5, -28.0, -29.0, -30.5, -32.0, -33.5, -35.0, -36.5, -38.0, -39.5, -41.0]
    }
    
    X_list = []
    Y_list = []
    
    for genre in genres:
        genre_path = os.path.join(base_dir, genre)
        if not os.path.exists(genre_path):
            continue
            
        # Scaling helper mapping
        norm_target = [(x - (-80.0)) / (0.0 - (-80.0)) for x in TARGET_CURVES[genre]]
        
        for file in os.listdir(genre_path):
            if file.endswith(".wav"):
                file_path = os.path.join(genre_path, file)
                print(f"Profiling [{genre.upper()}] track: {file}...")
                
                y, sr = librosa.load(file_path, sr=22050)
                
                # Extract 25-element features
                mel_spec = librosa.feature.melspectrogram(y=y, sr=22050, n_mels=20)
                mel_db = librosa.power_to_db(mel_spec, ref=np.max)
                average_spectrum = np.mean(mel_db, axis=1)
                norm_mels = [(x - (-80.0)) / (0.0 - (-80.0)) for x in average_spectrum]
                
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=4)
                mean_mfcc = np.mean(mfcc, axis=1)
                norm_mfcc = list((mean_mfcc - (-200.0)) / (200.0 - (-200.0)))
                
                rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
                mean_rolloff = np.mean(rolloff)
                norm_rolloff = [min(1.0, max(0.0, mean_rolloff / 11025.0))]
                
                X_list.append(norm_mels + norm_mfcc + norm_rolloff)
                Y_list.append(norm_target)
                
    np.save("X_dataset.npy", np.array(X_list))
    np.save("Y_dataset.npy", np.array(Y_list))
    print(f"\n✔ Matrices successfully built! Shapes: X={np.array(X_list).shape}, Y={np.array(Y_list).shape}")

if __name__ == "__main__":
    compile_production_matrix()
# Gera uma fala a partir de texto + descrição de voz (voice design). Sem clonagem.
import sys, json, soundfile as sf
from voxcpm import VoxCPM
pedidos = json.load(open(sys.argv[1], encoding="utf-8"))
modelo = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
for p in pedidos:
    texto = f"({p['voz']}){p['texto']}"
    wav = modelo.generate(text=texto, cfg_value=2.0, inference_timesteps=10)
    sf.write(f"saida/{p['nome']}.wav", wav, modelo.tts_model.sample_rate)
    print("ok", p["nome"], flush=True)

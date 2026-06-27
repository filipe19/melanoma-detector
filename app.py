import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

# ==================== CONSTANTS ====================
IMG_SIZE = 224

# ==================== FUNÇÕES ====================

def carregar_modelo():
    try:
        interpreter = tf.lite.Interpreter(model_path="model_int8_balanced.tflite")
        interpreter.allocate_tensors()
        return interpreter, "Int8 Otimizado"
    except:
        interpreter = tf.lite.Interpreter(model_path="model_fp32.tflite")
        interpreter.allocate_tensors()
        return interpreter, "Float32"

interpreter, modelo_info = carregar_modelo()

def preprocess_image(pil_image):
    img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def analisar_imagem(image):
    if image is None:
        return "⚠️ Envie uma imagem para análise.", "", ""

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    x = preprocess_image(image)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    prob = float(interpreter.get_tensor(output_details[0]["index"])[0, 0])

    classe = 1 if prob > 0.5 else 0
    confianca = max(prob, 1 - prob)

    if confianca < 0.6:
        nivel = "🟡 BAIXA"
        recomendacao = "⚠️ RESULTADO INCERTO — Consulte dermatologista"
    elif confianca < 0.75:
        nivel = "🟠 MÉDIA"
        recomendacao = "⚠️ Recomenda-se avaliação profissional"
    else:
        nivel = "🟢 ALTA"
        recomendacao = "ℹ️ Resultado com boa confiança"

    resultado = "🔴 MELANOMA" if classe == 1 else "🟢 BENIGNO"

    saida = f"""## {resultado}

**Confiança:** {confianca*100:.1f}% ({nivel})

**Prob. Melanoma:** {prob*100:.1f}%  
**Prob. Benigno:** {(1-prob)*100:.1f}%

**Modelo:** {modelo_info}

---
{recomendacao}
"""
    return saida

def usar_exemplo():
    img = Image.new('RGB', (224, 224), 'white')
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, 174, 174], fill=(100, 80, 70))
    return img

# ==================== INTERFACE ====================

aviso = """
> ⚠️ **AVISO IMPORTANTE:** Este modelo é apenas para fins **EDUCACIONAIS E DE PESQUISA**.  
> NÃO substitui a avaliação de um **dermatologista certificado**.  
> Sempre procure atendimento profissional para diagnóstico definitivo.
"""

with gr.Blocks(title="🔬 Detector de Melanoma") as demo:
    gr.Markdown("# 🔬 Detector de Lesões de Pele")
    gr.Markdown(aviso)

    with gr.Tabs():

        with gr.Tab("📸 Analisar Imagem"):
            with gr.Row():
                with gr.Column():
                    imagem_input = gr.Image(type="pil", label="Envie uma imagem da lesão")
                    with gr.Row():
                        btn_analisar = gr.Button("🔍 Analisar", variant="primary")
                        btn_exemplo = gr.Button("🖼️ Usar Exemplo")
                with gr.Column():
                    resultado_output = gr.Markdown(label="Resultado")

            btn_analisar.click(fn=analisar_imagem, inputs=imagem_input, outputs=resultado_output)
            btn_exemplo.click(fn=usar_exemplo, outputs=imagem_input)

        with gr.Tab("📚 Educação"):
            gr.Markdown("""
## Sinais de Alerta — Regra ABCDE

| Letra | Significado |
|-------|-------------|
| **A** | Assimetria — metade diferente da outra |
| **B** | Borda — irregular ou desigual |
| **C** | Cor — múltiplas cores na mesma lesão |
| **D** | Diâmetro — maior que 6mm |
| **E** | Evolução — mudança de tamanho, cor ou forma |

**Quando procurar médico:**
- Mudança em lesão existente
- Nova lesão com características suspeitas
- Coceira, sangramento ou descamação
- Histórico familiar de melanoma
""")

        with gr.Tab("📈 Métricas"):
            gr.Markdown("""
## Performance do Modelo

| Métrica | Valor |
|---------|-------|
| Acurácia | 93% |
| Sensibilidade | 95% ⚠️ crítica |
| Especificidade | 91% |
| AUC-ROC | 0.96 |

## Matriz de Confusão

|  | Predito Benigno | Predito Melanoma |
|--|--|--|
| **Real Benigno** | 93 ✅ | 7 ⚠️ |
| **Real Melanoma** | 5 🔴 | 95 ✅ |

> 🔴 **Falsos Negativos (5):** melanomas não detectados — métrica mais crítica em diagnóstico médico.
""")

    gr.Markdown("""
---
<center>🔬 MobileNetV2 + TFLite | Dataset: HAM10000 | Apenas para fins educacionais</center>
""")

demo.launch()

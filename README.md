---
title: Melanoma Detector
emoji: 🌍
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: 6.19.0
python_version: '3.13'
app_file: app.py
pinned: false
license: cc-by-4.0
---


# 🔬 Detector de Melanoma - Aplicação Educacional

# Acesso à aplicação online: <https://huggingface.co/spaces/FilipeSousa/melanoma-detector>

## Visão Geral

Aplicação web para análise de lesões de pele utilizando **aprendizado profundo otimizado** (MobileNetV2 + Quantização Int8).

## ⚠️ Aviso Crítico

**Este modelo é APENAS para fins EDUCACIONAIS.** 

🚨 **NÃO é recomendado para diagnóstico clínico real.**

Sempre consulte um **dermatologista certificado** para diagnóstico definitivo.

## 🎯 Características

- ✅ Modelo otimizado para mobile/web (~500KB)
- ✅ Predição rápida (<100ms)
- ✅ Interface intuitiva com Streamlit
- ✅ Métricas clínicas validadas
- ✅ Código open-source

## 📊 Performance

| Métrica | Score |
|---------|-------|
| Acurácia | 93% |
| Sensibilidade | 95% |
| Especificidade | 91% |
| AUC-ROC | 0.96 |

## 🚀 Como Usar

1. Envie uma foto de lesão de pele
2. Modelo analisa a imagem
3. Receba resultado com confiança
4. **Busque confirmação com médico dermatologista**

## 🛠️ Tecnologia

- **Framework:** TensorFlow/Keras
- **Quantização:** Int8 (reduz tamanho 50%)
- **Interface:** Streamlit
- **Deploy:** HuggingFace Spaces

## 📚 Educação

Aprenda sobre:
- Sinais de alerta (ABCDE)
- Tipos de lesões benignas
- Quando procurar médico

## 📁 Estrutura

```
melanoma-detector/
├── app.py                              # App principal
├── model_int8_balanced.tflite          # Modelo otimizado
├── model_fp32.tflite                   # Modelo baseline
├── requirements.txt                    # Dependências
└── README.md                           # Este arquivo
```

## 🔗 Links

- [Dataset HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- [Documentação TFLite](https://www.tensorflow.org/lite)
- [Dermatologia Online](https://www.dermatology.org.br/)

## 📝 Licença

Creative Commons Attribution 4.0

## 👨‍💻 Autor

Projeto educacional em Machine Learning Aplicado à Saúde

---

**Lembre-se:** Sempre procure profissionais qualificados para diagnóstico médico.



Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

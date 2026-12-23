"""Optional PyTorch SDPA execution for the existing BERT attention weights."""
import types
import torch.nn.functional as F


def _forward(self, hidden_states, attention_mask=None, head_mask=None,
             encoder_hidden_states=None, encoder_attention_mask=None,
             past_key_value=None, output_attentions=False):
    # Preserve Hugging Face behavior for modes outside this bidirectional encoder.
    if (head_mask is not None or encoder_hidden_states is not None
            or past_key_value is not None or output_attentions or self.is_decoder
            or self.position_embedding_type != 'absolute'):
        return self._ip2_eager_forward(hidden_states, attention_mask, head_mask,
            encoder_hidden_states, encoder_attention_mask, past_key_value, output_attentions)
    query = self.transpose_for_scores(self.query(hidden_states))
    key = self.transpose_for_scores(self.key(hidden_states))
    value = self.transpose_for_scores(self.value(hidden_states))
    result = F.scaled_dot_product_attention(query, key, value,
        attn_mask=attention_mask, dropout_p=self.dropout.p if self.training else 0.0)
    result = result.permute(0, 2, 1, 3).contiguous()
    return (result.view(*result.size()[:-2], self.all_head_size),)


def enable_bert_sdpa(model):
    for layer in model.encoder.layer:
        attention = layer.attention.self
        attention._ip2_eager_forward = attention.forward
        attention.forward = types.MethodType(_forward, attention)

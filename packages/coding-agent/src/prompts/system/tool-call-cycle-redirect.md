<system-interrupt reason="tool_call_loop_detected">
You are cycling: the same {{period}}-turn sequence of tool calls ran {{count}} times back to back, each time with the same calls. One cycle, turn by turn:
{% for step in cycle %}
- `{{ step }}`
{% endfor %}

Last result (truncated): `{{result_summary}}`

Running this sequence again will return the same results. NEVER start it again. Act on what the results already showed: change the operation, choose a different tool, or summarize findings and yield if complete.
</system-interrupt>

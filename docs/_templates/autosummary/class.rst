{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}

{% block attributes %}
{% set public_attrs = attributes | reject("in", inherited_members) | list %}
{% if public_attrs %}
.. rubric:: Attributes

.. autosummary::
{% for item in public_attrs %}
   ~{{ name }}.{{ item }}
{%- endfor %}
{% endif %}
{% endblock %}

{% block methods %}
{% set public_methods = methods | reject("equalto", "__init__") | reject("in", inherited_members) | list %}
{% if public_methods %}
.. rubric:: Methods

.. autosummary::
{% for item in public_methods %}
   ~{{ name }}.{{ item }}
{%- endfor %}
{% endif %}
{% endblock %}

{% if public_attrs %}
.. rubric:: Attribute details

{% for item in public_attrs %}
.. autoattribute:: {{ [objname, item] | join(".") }}
{%- endfor %}
{% endif %}

{% if public_methods %}
.. rubric:: Method details

{% for item in public_methods %}
.. automethod:: {{ [objname, item] | join(".") }}
{%- endfor %}
{% endif %}

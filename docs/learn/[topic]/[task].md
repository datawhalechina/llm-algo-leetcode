---
layout: page
footer: false
---

<script setup>
import { useData } from 'vitepress'
import LearningLanding from '../../.vitepress/theme/LearningLanding.vue'

const { params } = useData()
</script>

<LearningLanding :page="params.landing" />

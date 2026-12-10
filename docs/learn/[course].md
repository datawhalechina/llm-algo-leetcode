---
layout: page
sidebar: false
footer: false
---

<script setup>
import { useData } from 'vitepress'
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const { params } = useData()
</script>

<LearningLanding :page="params.landing" />

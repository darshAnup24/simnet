import React from 'react'
import data from './data/pipeline_data.json'
import { Announcement, SiteHeader } from './components/Chrome.jsx'
import Hero from './components/Hero.jsx'
import About from './components/About.jsx'
import Features from './components/Features.jsx'
import { Benefits } from './components/Benefits.jsx'
import Testimonials from './components/Testimonials.jsx'
import Faq from './components/Faq.jsx'
import Waitlist from './components/Waitlist.jsx'
import Footer from './components/Footer.jsx'

export default function App() {
  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <div className="page" id="top">
        <Announcement />
        <SiteHeader />
        <main id="main">
          <Hero />
          <About />
          <Features />
          <Benefits data={data} />
          <Testimonials />
          <Faq data={data} />
          <Waitlist />
        </main>
        <Footer data={data} />
      </div>
    </>
  )
}
